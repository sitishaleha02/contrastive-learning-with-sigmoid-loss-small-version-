import argparse
import os
import numpy as np
from tqdm import tqdm

import torch

from transformers import ViTFeatureExtractor, AutoTokenizer

import os
import sys

# Add project root to Python path (one level up from /evaluation)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 👇 reuse everything from your training file
from train_vit_bert_coco_sigmoid import (
    ViT_BERT_Sigmoid,
    build_dataloader,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset_name", type=str, default="jxie/coco_captions")
    parser.add_argument("--eval_split", type=str, default="validation[:5000]")
    parser.add_argument("--max_samples", type=int, default=None)

    parser.add_argument("--vit_name", type=str, default="google/vit-base-patch16-224-in21k")
    parser.add_argument("--bert_name", type=str, default="bert-base-uncased")
    parser.add_argument("--proj_dim", type=int, default=256)

    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to training checkpoint, e.g. vit_bert_coco_sigmoid_bs32_ep1/epoch_1.pt")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--output_path", type=str, default="embeddings/vit_bert_coco_val5k_embeds.npz")

    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    device = (
        args.device
        if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using device: {device}")

    print("Loading feature extractor & tokenizer...")
    feature_extractor = ViTFeatureExtractor.from_pretrained(args.vit_name)
    tokenizer = AutoTokenizer.from_pretrained(args.bert_name)

    print(f"Loading dataset {args.dataset_name} / split={args.eval_split}...")
    dl = build_dataloader(
        dataset_name=args.dataset_name,
        split=args.eval_split,
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
       # shuffle=False,   # 👈 VERY IMPORTANT for retrieval
    )

    print("Building model architecture...")
    model = ViT_BERT_Sigmoid(
        vit_name=args.vit_name,
        bert_name=args.bert_name,
        proj_dim=args.proj_dim,
    ).to(device)

    print(f"Loading checkpoint from {args.checkpoint}...")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    all_img_embeds = []
    all_txt_embeds = []
    all_captions = []


    with torch.no_grad():
        progress = tqdm(dl, total=len(dl), desc="Computing embeddings")

        for batch in progress:
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            img_emb = model.encode_image(pixel_values)
            txt_emb = model.encode_text(input_ids, attention_mask)

            all_img_embeds.append(img_emb.cpu().numpy())
            all_txt_embeds.append(txt_emb.cpu().numpy())
            all_captions.extend(batch["captions"])

            progress.set_postfix({
                "img_batch": img_emb.shape[0]
            })


    image_embeds = np.concatenate(all_img_embeds, axis=0)
    text_embeds = np.concatenate(all_txt_embeds, axis=0)

    print(f"Final shapes: image_embeds={image_embeds.shape}, text_embeds={text_embeds.shape}")
    print(f"Saving to {args.output_path}...")

    np.savez(
        args.output_path,
        image_embeds=image_embeds,
        text_embeds=text_embeds,
        captions=np.array(all_captions, dtype=object),
    )

    print("Done.")


if __name__ == "__main__":
    main()
