# main_zero_shot_siglit_like.py

import os
import torch
from models.load_siglip import processor, model, device
from mydatasets.prepare_coco import load_coco
from evaluation.compute_embeddings import embed_dataset
from evaluation.eval_retrieval import recall

CKPT = "checkpoints/siglit_like_epoch1.pt"

def main():
    if os.path.exists(CKPT):
        print("Loading SigLiT-like checkpoint...")
        state = torch.load(CKPT, map_location=device)
        model.load_state_dict(state, strict=False)
    else:
        print("Checkpoint not found.")

    ds = load_coco(max_examples=5000)
    img, txt = embed_dataset(model, processor, ds)
    sims = img @ txt.T
    r1_i2t, r1_t2i = recall(sims, k=1)

    print(f"SigLiT-like R@1 I->T: {r1_i2t:.4f}   T->I: {r1_t2i:.4f}")


if __name__ == "__main__":
    main()
