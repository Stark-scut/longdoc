"""Offline DocScope Dev sampling. No judge, reward or answer extraction."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from PIL import Image
from agent.documents import Page
from agent.launcher import check_gpus
from agent.logging import atomic, fingerprint, read, sha
from agent.reasoner import V5C_PROMPT
from training.reasoner_rl.docscope import DATA, D, R, jsonl, lines
from .prepare import BASE, image_tokens

DEFAULT_OUT = R/'output/docscope_dev/qwen35_9b_v5c_n8'
SAMPLING = dict(n=8, temperature=0.8, top_p=1.0, top_k=0, max_tokens=1024)
IMAGE = '<|vision_start|><|image_pad|><|vision_end|>'


def pages_for_dev(root, cases):
    needed = {(q['pdf']['doc_id_str'], e['page']) for q in cases for e in q['evidences']}
    blocks = {}
    for r in lines(D/'stage2_blocks_cache.jsonl'):
        k = r['doc_id'], r['page_num']
        if k in needed:
            if k in blocks or r['dpi'] != 144:
                raise ValueError(f'Unexpected OCR metadata for {k}')
            blocks[k] = r['blocks']
    if blocks.keys() != needed:
        raise ValueError(f'Missing pages: {needed - blocks.keys()}')
    pages = {}
    for doc in sorted({d for d, _ in needed}):
        inventory = read(DATA/'inventory'/f'{doc}.json')
        for rec in inventory['pages']:
            key = doc, rec['source_page']
            if key not in needed:
                continue
            idx = rec['page']
            if key[1] != idx+1 or rec['issues']:
                raise ValueError(f'Invalid source page {key}: {rec["issues"]}')
            path = root/'pages'/doc/f'page_{idx}.png'
            if not path.exists():
                source = Path(rec['image']['path'])
                if sha(source) != rec['image']['sha256']:
                    raise ValueError(f'Changed page {source}')
                path.parent.mkdir(exist_ok=True, parents=True)
                with Image.open(source) as im:
                    img = im.convert('RGB')
                    img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                    tmp = path.with_suffix('.tmp')
                    img.save(tmp, 'PNG', compress_level=3)
                    tmp.replace(path)
            crops = {k: Path(v['path']) for k, v in rec['crops'].items()}
            for k, crop in crops.items():
                if sha(crop) != rec['crops'][k]['sha256']:
                    raise ValueError(f'Changed crop {crop}')
            pages[key] = Page(idx, path, blocks[key], crops)
    if pages.keys() != needed:
        raise ValueError('Missing inventory for one or more evidence pages')
    return pages


def build(root):
    from transformers import AutoTokenizer
    cases = [q for q in read(D/'benchmark.json') if q['split']=='dev']
    if len(cases)!=394 or len({q['id'] for q in cases})!=394:
        raise ValueError('Unexpected Dev split or duplicate IDs')
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    system = V5C_PROMPT.read_text()
    pages = pages_for_dev(root, cases)
    print('Source pages:', len(pages), flush=True)
    rows = []
    for idx, q in enumerate(cases):
        doc = q['pdf']['doc_id_str']
        gold = sorted({e['page'] for e in q['evidences']})
        if not gold:
            raise ValueError(f"No annotated pages for {q['id']}")
        text, images = ['Question: '+q['question']], []
        for num in gold:
            for part in pages[doc, num].parts():
                if part['type']=='text':
                    text.append(part['text'])
                else:
                    images.append(part['image_url']['url'].source['path'])
                    text.append(IMAGE)
        messages = [dict(role='system', content=system), dict(role='user', content=''.join(text))]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if prompt.count('<|image_pad|>') != len(images):
            raise ValueError(f"Image mismatch for {q['id']}")
        size = len(tok.encode(prompt, add_special_tokens=False)) + sum(image_tokens(p)-1 for p in images)
        rows.append(dict(dev_index=idx, qid=q['id'], doc_id=doc, question=q['question'],
                         gold_answer=q['answer']['answer_text'], is_answerable=q['answer']['is_answerable'],
                         evidence_pages_1based=gold, prompt=prompt, images=images, est_tokens=size,
                         seed=20261215 + idx*SAMPLING['n']))
    jsonl(root/'inputs.jsonl', rows)
    print('Prepared', len(rows), 'max tokens', max(r['est_tokens'] for r in rows),
          'max images', max(len(r['images']) for r in rows), flush=True)
    return rows


def engine_config():
    return dict(model=str(BASE), tensor_parallel_size=1, dtype='bfloat16', seed=42,
                gpu_memory_utilization=0.90, max_model_len=65536, max_num_seqs=24,
                max_num_batched_tokens=4096, enable_chunked_prefill=True,
                enable_prefix_caching=True, enforce_eager=True, mm_processor_cache_gb=1,
                limit_mm_per_prompt={'image':{'count':64, 'width':1024, 'height':1024}, 'video':0},
                mm_processor_kwargs={'min_pixels':4096, 'max_pixels':1048576})


def inputs(root, cfg):
    source = dict(benchmark=sha(D/'benchmark.json'), prompt=sha(V5C_PROMPT),
                  ocr=sha(D/'stage2_blocks_cache.jsonl'), sampling=SAMPLING, engine=cfg)
    manifest = root/'manifest.json'
    if manifest.exists():
        saved = read(manifest)
        if saved['source'] != source or saved['inputs_sha'] != sha(root/'inputs.jsonl'):
            raise ValueError('Incompatible inputs or configuration. Use a new --output-dir.')
        rows = list(lines(root/'inputs.jsonl'))
    else:
        rows = build(root)
        atomic(manifest, dict(source=source, inputs_sha=sha(root/'inputs.jsonl')))
    for r in rows:
        if (r['est_tokens']+SAMPLING['max_tokens']>cfg['max_model_len'] or
                len(r['images'])>cfg['limit_mm_per_prompt']['image']['count']):
            raise ValueError('Would exceed limits: '+r['qid'])
    return rows


def request(row):
    images = []
    for path in row['images']:
        with Image.open(path) as im:
            images.append(im.convert('RGB'))
    return {'prompt':row['prompt'], 'multi_modal_data':{'image':images}}


def records(row, result):
    choices = sorted(result.outputs, key=lambda c:c.index)
    if [c.index for c in choices] != list(range(SAMPLING['n'])):
        raise RuntimeError('Incomplete sample set: '+row['qid'])
    info = {k:row[k] for k in ('dev_index','qid','doc_id','question','gold_answer',
                               'is_answerable','evidence_pages_1based')}
    return [dict(**info, sample_index=c.index, seed=row['seed']+c.index,
                 prompt_tokens=len(result.prompt_token_ids), completion_tokens=len(c.token_ids),
                 finish_reason=c.finish_reason, raw_output=c.text) for c in choices]


def completed(root, row):
    file = root/'samples'/f"{row['dev_index']:04d}.json"
    if not file.exists():
        return []
    data = read(file)
    if (data['fingerprint']!=fingerprint(row) or
            [s['sample_index'] for s in data['outputs']]!=list(range(SAMPLING['n']))):
        raise ValueError(f'Invalid checkpoint {file}')
    return data['outputs']


def batches(rows):
    # Keep very long prompts separate to bound KV cache demand.
    group = []
    for row in sorted(rows, key=lambda r:r['est_tokens']):
        if group and (len(group)==3 or row['est_tokens']>12000):
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def infer(root, rows, gpu, config):
    done = {r['dev_index']:outputs for r in rows if (outputs:=completed(root,r))}
    todo = [r for r in rows if r['dev_index'] not in done]
    def progress():
        state = dict(questions=len(rows), completed=len(done), outputs=len(done)*SAMPLING['n'],
                     pending=len(rows)-len(done))
        atomic(root/'progress.json', state)
        print(f"{len(done)}/{len(rows)} questions | {state['outputs']} generations", flush=True)
    def export():
        jsonl(root/'generations.jsonl', (s for i in sorted(done) for s in done[i]))
    progress()
    export()
    if not todo:
        return
    check_gpus([gpu])
    from vllm import LLM, SamplingParams
    model = LLM(**config)
    for batch in batches(todo):
        results = model.generate([request(r) for r in batch],
                                 [SamplingParams(**SAMPLING,seed=r['seed']) for r in batch],
                                 use_tqdm=False)
        for row, result in zip(batch,results,strict=True):
            outputs = records(row,result)
            idx = row['dev_index']
            atomic(root/'samples'/f'{idx:04d}.json', dict(fingerprint=fingerprint(row), outputs=outputs))
            done[idx]=outputs
        with (root/'generations.jsonl').open('a') as handle:
            for row in batch:
                for s in done[row['dev_index']]:
                    print(json.dumps(s,ensure_ascii=False),file=handle)
        progress()
    export()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', type=int, default=6)
    p.add_argument('--output-dir',type=Path,default=DEFAULT_OUT)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if args.gpu<0:
        p.error('GPU must be a physical device index')
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(args.gpu),
                      HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                      VLLM_WORKER_MULTIPROC_METHOD='spawn', VLLM_USE_FLASHINFER_SAMPLER='0',
                      VLLM_USE_V2_MODEL_RUNNER='0', AGENT_REQUIRE_IDLE='1', AGENT_GPU_WAIT_SECONDS='0')
    for key in ('MASTER_ADDR','MASTER_PORT','RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE','NPROC_PER_NODE'):
        os.environ.pop(key,None)
    root=args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=engine_config()
        rows=inputs(root,config)
        print('GPU',args.gpu, 'Dev questions',len(rows), 'samples per question',SAMPLING['n'], 'output',root,flush=True)
        if not args.prepare_only:
            infer(root,rows,args.gpu,config)
            print('Finished:', root/'generations.jsonl',flush=True)


if __name__=='__main__':
    main()
