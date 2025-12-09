# main_zero_shot_cifar100_contrastive.py
# Zero-shot classification on CIFAR-100 using our ViT-BERT contrastive model

import os
import sys
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100
from transformers import ViTFeatureExtractor, AutoTokenizer

# ---------------------------------------------------------------------
# Add project root to sys.path
# ---------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------
# Adjust this import to match your actual file / class name
from train_vit_bert_coco_sigmoid import ViT_BERT_Sigmoid

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
DATA_ROOT = os.path.join(ROOT_DIR, "data")  # where CIFAR100 will be stored
SPLIT = "test"                              # "train" or "test"
BATCH_SIZE = 64
MAX_EXAMPLES: int | None = None  # e.g. 1000 for quick test, or None for full split

CKPT_PATH = "vit_bert_coco_sigmoid_bs64x32_ep2/epoch_2.pt"
VIT_NAME = "google/vit-base-patch16-224-in21k"
BERT_NAME = "bert-base-uncased"
PROJ_DIM = 256


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create processors once (similar to SigLIP's 'processor')
image_processor = ViTFeatureExtractor.from_pretrained(VIT_NAME)
tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)


# ---------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------
def load_model(device: torch.device) -> ViT_BERT_Sigmoid:
    model = ViT_BERT_Sigmoid(
        vit_name=VIT_NAME,
        bert_name=BERT_NAME,
        proj_dim=PROJ_DIM,
    ).to(device)

    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


model = load_model(device)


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
    Encode class text prompts with the ViT-BERT contrastive text tower.
    Returns:
      class_embs: (C, d) L2-normalized
    """
    prompts = build_prompts(classnames)
    all_embs = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(prompts), 64):
            batch = prompts[i : i + 64]
            text_inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            text_embs = model.encode_text(
                text_inputs["input_ids"],
                text_inputs["attention_mask"],
            )  # (B, d)

            text_embs = torch.nn.functional.normalize(text_embs, dim=-1)
            all_embs.append(text_embs)

    return torch.cat(all_embs, dim=0)  # (C, d)


# ---------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------
def main():
    print("=== Zero-shot Classification on CIFAR-100 (ViT-BERT Contrastive) ===")
    print("Using our contrastive ViT-BERT checkpoint (NO extra fine-tuning here).")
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
            # preprocess images with ViT image processor
            img_inputs = image_processor(
                images=list(images),
                return_tensors="pt",
            )
            pixel_values = img_inputs["pixel_values"].to(device)

            img_embs = model.encode_image(pixel_values)  # (B, d)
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

    print("=== Zero-shot CIFAR-100 Results (ViT-BERT Contrastive) ===")
    print(f"Top-1 accuracy: {top1_acc:.2f}%")
    print(f"Top-5 accuracy: {top5_acc:.2f}%")


if __name__ == "__main__":
    main()
