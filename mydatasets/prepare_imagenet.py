# mydatasets/prepare_imagenet.py

import os
from typing import Optional, Tuple

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ----------------------------------------------------
# Config – change this to your actual ImageNet root
# ----------------------------------------------------
IMAGENET_ROOT = r"D:\datasets\imagenet"  # <-- your path

# ----------------------------------------------------
# Class names (ImageNet-1k)
# We expect a file: imagenet_classes.txt (1000 lines)
# in the SAME directory as this script.
# Each line: e.g. "tench", "goldfish", ...
# ----------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSNAMES_PATH = os.path.join(_THIS_DIR, "imagenet_classes.txt")


def load_imagenet_classnames(path: str = CLASSNAMES_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"imagenet_classes.txt not found at {path}. "
            "Create a file with 1000 lines (one class name per line, in order)."
        )
    with open(path, "r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    if len(names) != 1000:
        raise ValueError(f"Expected 1000 class names, got {len(names)}.")
    return names


IMAGENET_CLASSNAMES = load_imagenet_classnames()


# ----------------------------------------------------
# Dataset + Dataloader (ImageFolder version)
# ----------------------------------------------------
def load_imagenet(
    split: str = "val",
    batch_size: int = 64,
    num_workers: int = 4,
    max_examples: Optional[int] = None,
) -> Tuple[DataLoader, int]:
    """
    Load ImageNet using ImageFolder, avoiding the official devkit.
    Directory must contain 'train' or 'val' folders with class subfolders.
    """
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'.")

    split_dir = os.path.join(IMAGENET_ROOT, split)

    # Keep images as PIL; processor will do ToTensor + normalization
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        # no ToTensor() here
    ])

    dataset = datasets.ImageFolder(root=split_dir, transform=transform)

    if max_examples is not None:
        from torch.utils.data import Subset
        dataset = Subset(dataset, list(range(min(max_examples, len(dataset)))))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return loader, len(dataset)
