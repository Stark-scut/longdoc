"""Greedy pilot validation with the direct reward (not the DocScope official metric)."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from PIL import Image
from agent.launcher import check_gpus
from agent.logging import atomic, sha, read
from training.reasoner_rl.docscope import lines
from .prepare import BASE, OUT
from .reward import reward


def encode(processor, row):
    prompt = processor.tokenizer.apply_chat_template(
        row["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt = prompt.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")
    images = []
    for path in row["images"]:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    inputs = processor(text=[prompt], images=images, return_tensors="pt")
    if inputs.input_ids.shape[1] > 7168 or len(inputs.image_grid_thw) != len(images):
        raise ValueError("Validation prompt or image count outside pilot limits")
    return inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--checkpoint", type=Path, help="LoRA or full checkpoint. Omit for base.")
    p.add_argument("--output-dir", type=Path, help="New directory for this evaluation")
    args = p.parse_args()
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu),
                      AGENT_REQUIRE_IDLE="1", HF_HUB_OFFLINE="1")
    check_gpus([args.gpu])
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    adapter = args.checkpoint and (args.checkpoint/"adapter_config.json").is_file()
    model_path = BASE if adapter or not args.checkpoint else args.checkpoint
    processor = AutoProcessor.from_pretrained(BASE, local_files_only=True)
    processor.image_processor.size = {"longest_edge": 1048576, "shortest_edge": 4096}
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16,
                    device_map={"": 0}, attn_implementation="flash_attention_2", local_files_only=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.checkpoint))
    model.eval()
    data = OUT/"validation.jsonl"
    digest = sha(data)
    if digest != read(OUT/"manifest.json")["validation"]["sha"]:
        raise ValueError("Validation data changed")
    out = args.output_dir or OUT/"eval"/f"{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    out.mkdir(parents=True)
    scores = []
    with torch.inference_mode(), (out/"results.jsonl").open("x") as handle:
        for row, meta in zip(lines(data), lines(OUT/"validation.audit.jsonl"), strict=True):
            inputs = encode(processor, row).to(model.device)
            tokens = model.generate(**inputs, do_sample=False, max_new_tokens=1024)
            text = processor.tokenizer.decode(tokens[0,inputs.input_ids.shape[1]:], skip_special_tokens=True)
            value = reward(text, row['solution'])
            scores.append((meta["state"],value))
            print(json.dumps(dict(**meta, ref=row["solution"], output=text, reward=value),ensure_ascii=False),
                  file=handle, flush=True)
            print(len(scores), meta["state"], value, flush=True)
    report = dict(checkpoint=str(args.checkpoint or BASE), data_sha=digest)
    for group in ("T1","T2","all"):
        vals = [v for k,v in scores if k==group or group=="all"]
        report[group] = dict(n=len(vals), correct=vals.count(1.), invalid=vals.count(-.1),
                             accuracy=vals.count(1.)/len(vals))
    atomic(out/"summary.json",report)
    print(out,report)


if __name__ == "__main__":
    main()
