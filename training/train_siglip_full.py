# training/train_siglip_full.py

import os
import sys
import argparse

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from models.load_siglip import processor, model, device
from models.loss import SigmoidContrastiveLoss
from mydatasets.prepare_coco import load_coco
from utils.dataloader import make_loader

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def get_args():
    parser = argparse.ArgumentParser()

    # data / batching
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--max_examples", type=int, default=5000)

    # training
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)

    # logging / checkpoint
    parser.add_argument("--run_name", type=str, default=None)

    return parser.parse_args()


def main():
    args = get_args()
    print("Using device:", device)

    eff_batch = args.batch_size * args.grad_accum_steps
    print(f"Micro batch size = {args.batch_size}")
    print(f"Grad accum steps = {args.grad_accum_steps}")
    print(f"Effective batch  = {eff_batch}")

    # 1. Load dataset
    print("Loading COCO subset...")
    ds = load_coco(max_examples=args.max_examples)

    # 2. Dataloader
    print("Building dataloader...")
    train_loader = make_loader(ds, processor, batch_size=args.batch_size)

    # 3. Loss + optimizer
    criterion = SigmoidContrastiveLoss().to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    model.train()

    # ---- watch any trainable vision weight (optional) ----
    named_params = [
        (n, p)
        for n, p in model.named_parameters()
        if p.requires_grad
        and "vision_model" in n
        and "weight" in n
    ]
    watch_name, watch_param = named_params[0]
    print("Watching parameter:", watch_name)
    w_before = watch_param.view(-1)[0].item()
    print("Before training weight:", w_before)

    # 4. Training loop with gradient accumulation
    global_step = 0
    for epoch in range(args.epochs):
        pbar = tqdm(train_loader, desc=f"SigLIP full Epoch {epoch+1}")
        optimizer.zero_grad()

        for step, (batch_enc, _texts) in enumerate(pbar):
            batch_enc = {k: v.to(device) for k, v in batch_enc.items()}

            outputs = model(**batch_enc)
            img = F.normalize(outputs.image_embeds, dim=-1)
            txt = F.normalize(outputs.text_embeds, dim=-1)

            loss = criterion(img, txt)
            loss = loss / args.grad_accum_steps
            loss.backward()

            if (step + 1) % args.grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

            pbar.set_postfix({"loss": f"{loss.item() * args.grad_accum_steps:.4f}"})

    w_after = watch_param.view(-1)[0].item()
    print("After  training weight:", w_after)

    # 5. Save checkpoint
    save_dir = os.path.join(ROOT_DIR, "checkpoints")
    os.makedirs(save_dir, exist_ok=True)

    run_name = args.run_name or f"siglip_effbs{eff_batch}"
    save_path = os.path.join(save_dir, f"{run_name}.pt")
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    print("Training finished.")


if __name__ == "__main__":
    main()
