"""Build or resume all DocScope page shards on one GPU, then reuse the Agent server."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import uuid

from agent.logging import atomic, fingerprint, read, sha
from agent.retrieval import load_index
from evaluations.agent.encode_colembed_pages import model_identity, is_encoded


def plan_for(pack):
    plan=read(pack/"plan.json")
    content={k:v for k,v in plan.items() if k not in {"complete","index_id"}}
    if fingerprint(content)!=plan["index_id"] or len(plan["documents"])!=273:
        raise ValueError("Expected complete 273-PDF DocScope page inventory")
    return plan


def choose_gpu(gpu):
    def query(fields):
        return subprocess.check_output(["nvidia-smi",fields,"--format=csv,noheader,nounits"],
                                       text=True,timeout=15).splitlines()
    busy={line.strip() for line in query("--query-compute-apps=gpu_uuid")}
    for line in query("--query-gpu=index,uuid,name,memory.free,utilization.gpu"):
        i,ident,name,free,util=map(str.strip,line.split(","))
        if gpu in ("auto",i) and "3090" in name and ident not in busy and int(free)>23000 and int(util)<5:
            return i
    raise RuntimeError("No requested idle 3090 on cn7")


def verify_inputs(pack,plan,model):
    identity=model_identity(model)
    if any(identity[k]!=v for k,v in plan["model"].items() if k!="path"):
        raise ValueError("ColEmbed model metadata mismatch")
    for name,digest in plan["weights_sha256"].items():
        if sha(model/name)!=digest:
            raise ValueError("Changed ColEmbed weights: "+name)
    for doc,entry in plan["documents"].items():
        for i,item in enumerate(entry["pages"]):
            if item["page_index"]!=i or item["image"]!=f"{doc}/page_{i}.png" or sha(pack/item["image"])!=item["sha256"]:
                raise ValueError(f"Missing or different page: {doc} {i}")


def valid_shard(plan,index,doc):
    from safetensors import SafetensorError, safe_open
    entry=plan["documents"][doc]
    path=index/entry["embedding_file"]
    try:
        if not is_encoded(path,entry["pages"],plan["index_id"],plan["model"]["embedding_dim"]):
            return False
        with safe_open(path,framework="pt",device="cpu") as f:
            return (f.metadata() or {}).get("doc_id")==doc
    except (OSError,KeyError,SafetensorError):
        return False


def encode_documents(plan,pack,index,model_dir,batch,pending):
    """Encode only assigned PDFs. The parent owns the lock and full manifest."""
    from PIL import Image
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModel
    (index/"documents").mkdir(parents=True,exist_ok=True)
    dim=plan["model"]["embedding_dim"]
    if pending:
        model=AutoModel.from_pretrained(model_dir,local_files_only=True,trust_remote_code=True,
                                     device_map="cuda",dtype=torch.bfloat16,
                                     attn_implementation=plan["attn_implementation"]).eval()
        for position,(doc,entry) in enumerate(pending,1):
            if shutil.disk_usage(index).free<2*1024**3:
                raise OSError("Low disk space during indexing")
            with ExitStack() as stack,torch.inference_mode():
                images=[stack.enter_context(Image.open(pack/x["image"])) for x in entry["pages"]]
                vectors=model.forward_images(images,batch_size=batch).cpu().contiguous()
            if (vectors.ndim!=3 or vectors.shape[0]!=len(images) or not vectors.shape[1] or
                    vectors.shape[2]!=dim or not torch.isfinite(vectors).all()):
                raise ValueError("Invalid image embeddings: "+doc)
            path=index/entry["embedding_file"]
            tmp=path.with_suffix("."+uuid.uuid4().hex+".tmp")
            try:
                save_file(dict(embeddings=vectors,page_indices=torch.arange(len(images))),tmp,
                          metadata=dict(doc_id=doc,index_id=plan["index_id"]))
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
            if not valid_shard(plan,index,doc):raise ValueError(f"Invalid shard {doc}")
            print(f"Indexed {position}/{len(pending)} {doc} {tuple(vectors.shape)}",flush=True)
            del vectors
        del model
        torch.cuda.empty_cache()


def build(plan,pack,index,model_dir,batch):
    meta=index/"manifest.json"
    if meta.exists() and read(meta)["index_id"]!=plan["index_id"]:
        raise ValueError("Use a new directory for a different index")
    pending=[(d,e) for d,e in plan["documents"].items() if not valid_shard(plan,index,d)]
    print("DocScope index",plan["index_id"],"remaining PDFs",len(pending),flush=True)
    if pending:
        atomic(meta,dict(plan,complete=False))
        encode_documents(plan,pack,index,model_dir,batch,pending)
    atomic(meta,dict(plan,complete=True))
    load_index(index,backend="transformers")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=Path("/media/data5/leizh/models/nemotron-colembed-vl-4b-v2"))
    parser.add_argument("--gpu",default="auto")
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--port",type=int,default=18406)
    parser.add_argument("--check",action="store_true",help="CPU-only page and model checks")
    args=parser.parse_args()
    if args.batch<1:parser.error("batch must be positive")
    pack=args.root/"pages"
    plan=plan_for(pack)
    verify_inputs(pack,plan,args.model)
    print("Verified all pages and ColEmbed model",flush=True)
    if args.check:return
    index=args.root/"index"/plan["index_id"]
    index.mkdir(exist_ok=True,parents=True)
    with (index/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=choose_gpu(args.gpu)
        print("Using GPU",gpu,flush=True)
        os.environ.update(CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER="PCI_BUS_ID",
                          HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
        build(plan,pack,index,args.model,args.batch)
        # Release the image encoder before initializing the original query server.
        import sys
        os.execv(sys.executable,[sys.executable,"-B","-u","-m","evaluations.agent.serve_colembed",
                 "--backend","nvidia","--model-dir",str(args.model),"--index-dir",str(index),
                 "--port",str(args.port),"--gpu-cache-gib","2"])


if __name__=="__main__":
    main()
