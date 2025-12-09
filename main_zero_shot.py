# main_zero_shot.py
# Zero-shot *classification* (technical pipeline demo) on COCO images

import os
import sys
import torch
from PIL import Image
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------
# Ensure project root is on sys.path
# ---------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------
from models.load_siglip import processor, model, device
from mydatasets.prepare_coco import load_coco  # HF COCO captions

# How many examples to evaluate. Set to None to use all.
MAX_EXAMPLES = 1000     # start small on CPU
BATCH_SIZE = 32

# ---------------------------------------------------------------------
# COCO 80 class names (single-label simplification)
# ---------------------------------------------------------------------
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]
NUM_CLASSES = len(COCO_CLASSES)


def build_prompts(classnames):
    return [f"a photo of a {name}" for name in classnames]


def encode_class_prompts(classnames: list[str]) -> torch.Tensor:
    """
    Encode class text prompts into normalized embeddings (C, d)
    using the text tower only.
    """
    prompts = build_prompts(classnames)
    all_embs = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(prompts), 64):
            batch = prompts[i: i + 64]
            inputs = processor(
                text=batch,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            inputs = {
                k: v.to(device)
                for k, v in inputs.items()
                if k in ("input_ids", "attention_mask", "position_ids")
            }

            text_embs = model.get_text_features(**inputs)  # (B, d)
            text_embs = torch.nn.functional.normalize(text_embs, dim=-1)
            all_embs.append(text_embs)

    return torch.cat(all_embs, dim=0)  # (C, d)


# ---------- NEW: custom collate for COCO HF dataset ----------
def coco_collate(batch):
    """
    batch: list of items from HF COCO dataset.
    Each item is a dict like {"image": PIL.Image, "caption": "...", ...}

    We:
      - convert images to RGB
      - keep images as list of PIL images (for processor)
      - create dummy labels (all zeros) just so the code runs

    NOTE: this is NOT real classification evaluation. For true
    zero-shot classification, you need a dataset with real labels.
    """
    if isinstance(batch[0], dict):
        images = []
        for b in batch:
            img = b["image"]
            if isinstance(img, Image.Image):
                img = img.convert("RGB")   # <-- FORCE 3-channel image
            images.append(img)
        labels = torch.zeros(len(batch), dtype=torch.long)
        return {"image": images, "label": labels}
    else:
        # In case you later use a proper (image, label) Dataset
        images, labels = zip(*batch)
        images_rgb = []
        for img in images:
            if isinstance(img, Image.Image):
                img = img.convert("RGB")
            images_rgb.append(img)
        labels = torch.tensor(labels, dtype=torch.long)
        return {"image": images_rgb, "label": labels}


def main():
    print("=== Zero-shot Classification on COCO (SigLIP pretrained) ===")
    print("Using original pretrained SigLIP (NO fine-tuned checkpoint).")

    model.to(device)
    model.eval()

    # 1. Load dataset (HF COCO captions)
    print(f"Loading COCO dataset for classification (max_examples={MAX_EXAMPLES})...")
    ds = load_coco(max_examples=MAX_EXAMPLES)

    # Use custom collate so we keep PIL images as lists
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=coco_collate,
    )

    # 2. Encode class prompts ONCE (text tower only)
    print("Encoding class text prompts...")
    class_embs = encode_class_prompts(COCO_CLASSES).to(device)  # (C, d)

    # 3. Loop over images and compute top-1 / top-5 (technically)
    print("Evaluating zero-shot classification...")
    top1_correct = 0
    top5_correct = 0
    total = 0  # counts how many samples we've seen so far (for indexing in prints)

    with torch.no_grad():
        for batch in loader:
            images = batch["image"]
            labels = batch["label"]  # dummy labels for now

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

            logits = img_embs @ class_embs.T  # (B, C)

            # --------- NEW: get top-1 / top-5 *indices* and class names ----------
            top1_pred = logits.argmax(dim=-1)          # (B,)
            top5_pred = logits.topk(5, dim=-1).indices  # (B, 5)

            # Print predicted class names for each sample in this batch
            for i in range(top1_pred.size(0)):
                global_idx = total + i  # running index over the whole dataset

                top1_idx = top1_pred[i].item()
                top1_name = COCO_CLASSES[top1_idx]

                top5_indices = top5_pred[i].tolist()
                top5_names = [COCO_CLASSES[j] for j in top5_indices]

                print(
                    f"[sample {global_idx:05d}] "
                    f"top-1: {top1_name:15s} | "
                    f"top-5: {top5_names}"
                )
            # -------------------------------------------------------

            labels_cpu = labels  # already on CPU

            # Top-1 accuracy (still using dummy labels)
            top1_correct += (top1_pred.cpu() == labels_cpu).sum().item()

            # Top-5 accuracy (still using dummy labels)
            top5_pred_cpu = top5_pred.cpu()
            labels_exp = labels_cpu.unsqueeze(-1)
            top5_correct += (top5_pred_cpu == labels_exp).any(dim=-1).sum().item()

            total += labels_cpu.size(0)

    top1_acc = top1_correct / total * 100
    top5_acc = top5_correct / total * 100

    print("=== Zero-shot COCO Classification Results (with dummy labels) ===")
    print(f"Top-1 accuracy: {top1_acc:.2f}%")
    print(f"Top-5 accuracy: {top5_acc:.2f}%")
    print("NOTE: This is NOT real accuracy, because COCO captions dataset has no class labels.")


if __name__ == "__main__":
    main()
