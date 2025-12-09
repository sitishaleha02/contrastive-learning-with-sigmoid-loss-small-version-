# main_zero_shot_imagenet.py

import os
import sys
from typing import List

import torch
from torch.utils.data import DataLoader

# ----------------------------------------------------
# Ensure project root is on sys.path
# ----------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# ----------------------------------------------------
# Project imports (your existing SigLIP loader)
# ----------------------------------------------------
from models.load_siglip import processor, model, device
from mydatasets.prepare_imagenet import load_imagenet, IMAGENET_CLASSNAMES


# Hyperparameters for evaluation
BATCH_SIZE = 64          # images per batch
NUM_WORKERS = 4
IMAGENET_SPLIT = "val"   # usually zero-shot is reported on val
MAX_EXAMPLES = None      # None = use full split


# ----------------------------------------------------
# Helper: encode class texts
# ----------------------------------------------------
def build_class_prompts(classnames: List[str]) -> List[str]:
    # Simple template; you can make it richer later
    return [f"a photo of a {name}" for name in classnames]


def encode_texts(
    texts: List[str],
    batch_size: int = 64,
) -> torch.Tensor:
    """
    Encode all class texts into embeddings (num_classes, d)
    using the SigLIP text tower.
    """
    all_embs = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            inputs = processor(
                text=batch_texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            outputs = model(**inputs)
            # SigLIP typically exposes text_embeds
            text_embs = outputs.text_embeds  # (B, d)
            text_embs = torch.nn.functional.normalize(text_embs, dim=-1)
            all_embs.append(text_embs)

    return torch.cat(all_embs, dim=0)  # (num_classes, d)


# ----------------------------------------------------
# Main evaluation loop
# ----------------------------------------------------
def evaluate_zero_shot_imagenet():
    print("=== Zero-shot classification on ImageNet (SigLIP pretrained) ===")
    print("Using original pretrained SigLIP (NO fine-tuned checkpoint).")

    model.to(device)
    model.eval()

    # 1. Load ImageNet
    print(
        f"Loading ImageNet {IMAGENET_SPLIT} split "
        f"(max_examples={MAX_EXAMPLES})..."
    )
    loader, total_samples = load_imagenet(
        split=IMAGENET_SPLIT,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        max_examples=MAX_EXAMPLES,
    )
    print(f"Total samples: {total_samples}")

    # 2. Prepare class text prompts + embeddings
    print("Building class prompts and encoding class embeddings...")
    class_prompts = build_class_prompts(IMAGENET_CLASSNAMES)
    class_embs = encode_texts(class_prompts, batch_size=64)  # (1000, d)
    class_embs = class_embs.to(device)

    # 3. Loop over images and evaluate top-1 / top-5
    top1_correct = 0
    top5_correct = 0
    seen = 0

    with torch.no_grad():
        for images, labels in loader:
            # images is a batch of PIL images (actually a list)
            img_inputs = processor(
                images=list(images),
                return_tensors="pt",
            ).to(device)

            outputs = model(**img_inputs)
            img_embs = outputs.image_embeds  # (B, d)
            img_embs = torch.nn.functional.normalize(img_embs, dim=-1)

            logits = img_embs @ class_embs.T

            # Top-1
            top1_pred = logits.argmax(dim=-1)  # (B,)
            top1_correct += (top1_pred == labels).sum().item()

            # Top-5
            top5_pred = logits.topk(5, dim=-1).indices  # (B, 5)
            # Compare each label with its row's top-5 predictions
            top5_correct += (
                (top5_pred == labels.unsqueeze(-1)).any(dim=-1).sum().item()
            )

            seen += labels.size(0)

            if seen % 1000 == 0:
                top1_acc = top1_correct / seen * 100
                top5_acc = top5_correct / seen * 100
                print(
                    f"Processed {seen}/{total_samples}   "
                    f"Top-1: {top1_acc:.2f}%   Top-5: {top5_acc:.2f}%"
                )

    top1_acc = top1_correct / seen * 100
    top5_acc = top5_correct / seen * 100
    print("=== Final Zero-shot Results on ImageNet ===")
    print(f"Top-1 accuracy: {top1_acc:.2f}%")
    print(f"Top-5 accuracy: {top5_acc:.2f}%")


if __name__ == "__main__":
    evaluate_zero_shot_imagenet()
