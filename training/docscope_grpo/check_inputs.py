"""CPU-only ms-swift multimodal tokenization and alignment test."""
import copy
import os

from training.reasoner_rl.docscope import lines
from .prepare import OUT, BASE
from .reward import number


def main():
    os.environ.update(IMAGE_MAX_TOKEN_NUM="1024", IMAGE_MIN_TOKEN_NUM="4")
    from swift.model import get_processor
    from swift.template import get_template
    from .plugin import DocScopeNumeric
    processor = get_processor(str(BASE), model_type="qwen3_5", download_model=False)
    template = get_template(processor, enable_thinking=False, max_length=7168, truncation_strategy='delete')
    template.set_mode('transformers')
    assert DocScopeNumeric()(['{"analysis":"sum","status":"answerable","answer":"3"}'], ['3']) == [1.]
    for split in ("validation", "train"):
        sizes = []
        for row, meta in zip(lines(OUT / f"{split}.jsonl"), lines(OUT / f"{split}.audit.jsonl"), strict=True):
            assert number(row["solution"]) is not None
            assert row['messages'][1]['content'].count('<image>') == len(row['images']) == meta['n_images']
            encoded = template.encode(copy.deepcopy(row))
            ids = encoded['input_ids']
            assert len(encoded['image_grid_thw']) == len(row['images'])
            assert len(ids) <= 7168 and ids.count(248056) > 0
            sizes.append(len(ids))
            if len(sizes) % 50 == 0:
                print(split, len(sizes), max(sizes))
        print(split, "rows", len(sizes), "maximum tokens", max(sizes))


if __name__ == '__main__':
    main()
