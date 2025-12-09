# main_zero_shot_cifar100.py
# Zero-shot classification on CIFAR-100 using pretrained SigLIP

import os
import sys
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100

# ---------------------------------------------------------------------
# Add project root to sys.path
# ---------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------
from models.load_siglip import processor, model, device

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
DATA_ROOT = os.path.join(ROOT_DIR, "data")  # where CIFAR100 will be stored
SPLIT = "test"                              # "train" or "test"
BATCH_SIZE = 64
MAX_EXAMPLES = None  # e.g. 1000 for quick test, or None for full split


# ---------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------
def load_cifar100(
    split: str = "test",
    max_examples: int | None = None,
) -> Tuple[torch.utils.data.Dataset, List[str]]:
    """
    Load CIFAR-100 as a classification dataset.
    Returns:
      - dataset: each item is (PIL_image, label_int)
      - class_names: list of 100 class strings
    """
    train = split == "train"
    ds = CIFAR100(
        root=DATA_ROOT,
        train=train,
        download=True,
    )  # images are PIL.Image, labels are ints

    if max_examples is not None:
        max_examples = min(max_examples, len(ds))
        ds = Subset(ds, list(range(max_examples)))

    # CIFAR100 has attribute 'classes' (list of 100 fine-label names)
    if isinstance(ds, Subset):
        class_names = ds.dataset.classes
    else:
        class_names = ds.classes

    return ds, class_names


# ---------------------------------------------------------------------
# Collate: keep images as list of PIL, stack labels to tensor
# ---------------------------------------------------------------------
def cifar_collate(batch):
    """
    batch: list of (PIL_image, label_int)
    Return:
      images: list[PIL.Image]
      labels: LongTensor (B,)
    """
    images, labels = zip(*batch)
    labels = torch.tensor(labels, dtype=torch.long)
    return list(images), labels


# ---------------------------------------------------------------------
# Prompt + text encoding
# ---------------------------------------------------------------------
def build_prompts(classnames: List[str]) -> List[str]:
    # simple template; you can play with wording later
    return [f"a photo of a {name}" for name in classnames]


def encode_class_prompts(classnames: List[str]) -> torch.Tensor:
    """
    Encode class text prompts with the SigLIP text tower only.
    Returns:
      class_embs: (C, d) L2-normalized
    """
    prompts = build_prompts(classnames)
    all_embs = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(prompts), 64):
            batch = prompts[i : i + 64]
            text_inputs = processor(
                text=batch,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            # keep only text tensors
            text_inputs = {
                k: v.to(device)
                for k, v in text_inputs.items()
                if k in ("input_ids", "attention_mask", "position_ids")
            }

            text_embs = model.get_text_features(**text_inputs)  # (B, d)
            text_embs = torch.nn.functional.normalize(text_embs, dim=-1)
            all_embs.append(text_embs)

    return torch.cat(all_embs, dim=0)  # (C, d)


# ---------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------
def main():
    print("=== Zero-shot Classification on CIFAR-100 (SigLIP pretrained) ===")
    print("Using original pretrained SigLIP (NO fine-tuned checkpoint).")
    print(f"Split: {SPLIT}, MAX_EXAMPLES={MAX_EXAMPLES}, BATCH_SIZE={BATCH_SIZE}")
    model.to(device)
    model.eval()

    # 1. Load CIFAR-100
    ds, class_names = load_cifar100(split=SPLIT, max_examples=MAX_EXAMPLES)
    print(f"Loaded CIFAR-100 {SPLIT} split with {len(ds)} samples.")
    print(f"Number of classes: {len(class_names)}")

    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=cifar_collate,
    )

    # 2. Encode class prompts once
    print("Encoding class text prompts...")
    class_embs = encode_class_prompts(class_names).to(device)  # (C, d)

    # 3. Evaluate
    print("Evaluating zero-shot classification...")
    top1_correct = 0
    top5_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            # preprocess images with SigLIP processor
            img_inputs = processor(
                images=list(images),
                return_tensors="pt",
            )
            img_inputs = {
                k: v.to(device)
                for k, v in img_inputs.items()
                if k == "pixel_values"
            }

            img_embs = model.get_image_features(**img_inputs)  # (B, d)
            img_embs = torch.nn.functional.normalize(img_embs, dim=-1)

            # similarity logits: (B, C)
            logits = img_embs @ class_embs.T

            labels = labels.to(logits.device)

            # Top-1
            top1_pred = logits.argmax(dim=-1)
            top1_correct += (top1_pred == labels).sum().item()

            # Top-5
            top5_pred = logits.topk(5, dim=-1).indices  # (B, 5)
            labels_exp = labels.unsqueeze(-1)
            top5_correct += (top5_pred == labels_exp).any(dim=-1).sum().item()

            total += labels.size(0)

    top1_acc = 100.0 * top1_correct / total
    top5_acc = 100.0 * top5_correct / total

    print("=== Zero-shot CIFAR-100 Results (SigLIP) ===")
    print(f"Top-1 accuracy: {top1_acc:.2f}%")
    print(f"Top-5 accuracy: {top5_acc:.2f}%")


if __name__ == "__main__":
    main()
