# training/train_siglit_like.py

import os
import sys

# ---------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from models.load_siglip import processor, device, siglip_name
from models.loss import SigmoidContrastiveLoss
from mydatasets.prepare_coco import load_coco
from utils.dataloader import make_loader

from transformers import AutoModel
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def build_siglit_like_model():
    model = AutoModel.from_pretrained(siglip_name).to(device)

    # freeze only vision backbone
    for name, param in model.named_parameters():
        if "vision_model" in name or "image_projection" in name:
            param.requires_grad = False

    return model


def main():
    print("Using device:", device)
    print("Building SigLiT-like model...")

    model = build_siglit_like_model()

    print("Loading COCO subset...")
    ds = load_coco(max_examples=5000)
    train_loader = make_loader(ds, processor, batch_size=32)

    criterion = SigmoidContrastiveLoss().to(device)

    # trainable parameters (text + projection)
    trainable = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        list(trainable) + list(criterion.parameters()),
        lr=3e-5,
        weight_decay=0.01,
    )

    model.train()

    for epoch in range(2):
        pbar = tqdm(train_loader, desc=f"SigLiT-like Epoch {epoch+1}")
        for batch_enc, _texts in pbar:
            batch_enc = {k: v.to(device) for k, v in batch_enc.items()}

            outputs = model(**batch_enc)
            img = F.normalize(outputs.image_embeds, dim=-1)
            txt = F.normalize(outputs.text_embeds, dim=-1)

            loss = criterion(img, txt)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "siglit_like_epoch1.pt")
    torch.save(model.state_dict(), save_path)
    print("SigLiT-like model saved to:", save_path)


if __name__ == "__main__":
    main()
