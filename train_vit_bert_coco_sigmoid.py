import argparse
import math
import os
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.loss import SigmoidContrastiveLoss
from functools import partial

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    BertModel,
    ViTFeatureExtractor,
    ViTModel,
)

from typing import List, Tuple
from PIL import Image
from transformers import ViTFeatureExtractor, AutoTokenizer
import torch

def coco_collate_fn(
    batch: List[Tuple[Image.Image, str]],
    feature_extractor: ViTFeatureExtractor,
    tokenizer: AutoTokenizer,
):
    images, captions = zip(*batch)

    # 🔥 ensure all images are 3-channel RGB
    images = [img.convert("RGB") for img in images]

    img_batch = feature_extractor(
        images=images,
        return_tensors="pt",
    )

    txt_batch = tokenizer(
        list(captions),
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    batch_dict = {
        "pixel_values": img_batch["pixel_values"],
        "input_ids": txt_batch["input_ids"],
        "attention_mask": txt_batch["attention_mask"],
        "captions": list(captions),
    }
    return batch_dict

class CocoDataset(torch.utils.data.Dataset):
    def __init__(self, hf_dataset):
        self.ds = hf_dataset

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        image = item["image"]
        caption = item["caption"]
        return image, caption


def build_dataloader(
    dataset_name: str,
    split: str,
    feature_extractor,
    tokenizer,
    batch_size: int,
    num_workers: int = 4,
    max_samples: int = None,
):
    ds = load_dataset(dataset_name, split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    wrapped = CocoDataset(ds)

    collate = partial(
        coco_collate_fn,
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )

    dl = DataLoader(
        wrapped,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate,
    )
    return dl


class ViT_BERT_Sigmoid(nn.Module):
    """
    ViT + BERT encoders with SigLIP-style sigmoid contrastive loss.
    """
    def __init__(
        self,
        vit_name: str = "google/vit-base-patch16-224-in21k",
        bert_name: str = "bert-base-uncased",
        proj_dim: int = 256,
    ):
        super().__init__()
        self.vit = ViTModel.from_pretrained(vit_name)
        self.bert = BertModel.from_pretrained(bert_name)

        img_hidden = self.vit.config.hidden_size
        txt_hidden = self.bert.config.hidden_size

        self.img_proj = nn.Linear(img_hidden, proj_dim)
        self.txt_proj = nn.Linear(txt_hidden, proj_dim)

        # SigLIP-style sigmoid contrastive loss
        self.criterion = SigmoidContrastiveLoss()

    def encode_image(self, pixel_values):
        outputs = self.vit(pixel_values=pixel_values)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        img_emb = self.img_proj(cls_emb)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        return img_emb

    def encode_text(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        txt_emb = self.txt_proj(cls_emb)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        return txt_emb

    def forward(self, pixel_values, input_ids, attention_mask):
        img_embeds = self.encode_image(pixel_values)
        txt_embeds = self.encode_text(input_ids, attention_mask)

        # SigLIP-style loss directly on normalized embeddings
        loss = self.criterion(img_embeds, txt_embeds)

        # we still return embeddings for logging/eval if needed
        return loss, img_embeds, txt_embeds



def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset_name", type=str, default="jxie/coco_captions")
    parser.add_argument("--train_split", type=str, default="train[:20000]")

    parser.add_argument("--vit_name", type=str, default="google/vit-base-patch16-224-in21k")
    parser.add_argument("--bert_name", type=str, default="bert-base-uncased")

    parser.add_argument("--proj_dim", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)

    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="vit_bert_coco_sigmoid")
    parser.add_argument("--device", type=str, default=None)


    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = (
        args.device
        if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using device: {device}")

    print("Loading feature extractor and tokenizer...")
    feature_extractor = ViTFeatureExtractor.from_pretrained(args.vit_name)
    tokenizer = AutoTokenizer.from_pretrained(args.bert_name)

    print("Building dataloader...")
    train_dl = build_dataloader(
        dataset_name=args.dataset_name,
        split=args.train_split,
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
    )

    print("Loading model...")
    model = ViT_BERT_Sigmoid(
        vit_name=args.vit_name,
        bert_name=args.bert_name,
        proj_dim=args.proj_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    total_updates = args.epochs * math.ceil(len(train_dl) / args.grad_accum_steps)
    print(f"Total optimizer updates: {total_updates}")

    global_step = 0
    model.train()

    for epoch in range(args.epochs):
        running_loss = 0.0
        progress_bar = tqdm(train_dl, total=len(train_dl), desc=f"Epoch {epoch+1}")

        for step, batch in enumerate(progress_bar):
            # Move tensors to device
            batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }

            loss, img_emb, txt_emb = model(
                pixel_values=batch["pixel_values"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )

            # gradient accumulation
            loss = loss / args.grad_accum_steps
            loss.backward()

            if (step + 1) % args.grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            running_loss += loss.item() * args.grad_accum_steps

            # update tqdm bar
            progress_bar.set_postfix(
                {"loss": f"{running_loss / (step + 1):.4f}", "step": global_step}
            )
        # save checkpoint per epoch
        ckpt_path = os.path.join(args.output_dir, f"epoch_{epoch+1}.pt")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "args": vars(args),
            },
            ckpt_path,
        )
        print(f"Saved checkpoint: {ckpt_path}")

    # save HF-style pieces if you want to reload encoders later
    model.vit.save_pretrained(os.path.join(args.output_dir, "vit_encoder"))
    model.bert.save_pretrained(os.path.join(args.output_dir, "bert_encoder"))
    feature_extractor.save_pretrained(os.path.join(args.output_dir, "vit_feature_extractor"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "bert_tokenizer"))

    print("Training finished.")


if __name__ == "__main__":
    main()
