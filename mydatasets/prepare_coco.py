# mydatasets/prepare_coco.py

from datasets import load_dataset

def load_coco(max_examples: int = 10_000):
    """
    Load a subset of COCO captions as an image-text dataset.

    Uses jxie/coco_captions on the Hugging Face Hub.
    Each row already has: image, filename, cocoid, caption
    """
    # 1. load HF dataset (train split)
    ds = load_dataset("jxie/coco_captions", split="train")  # <= key change

    # 2. take a random subset for speed
    max_examples = min(max_examples, len(ds))
    ds = ds.shuffle(seed=42).select(range(max_examples))
    #ds = load_coco(max_examples=None)

    # This dataset already has field "caption" (single string) and "image",
    # so we don't need to map or remove columns.
    return ds
