import argparse
import numpy as np
from tqdm import tqdm


def compute_recall_at_k(sim_matrix, k: int):
    """
    sim_matrix: (N, N)
    Ground truth for query i is target i (positive pair).
    Progress bar added because N can be large.
    """
    n = sim_matrix.shape[0]
    correct = 0

    # tqdm over queries
    for i in tqdm(range(n), desc=f"R@{k} evaluation"):
        # sort similarities for query i
        topk = np.argpartition(-sim_matrix[i], k)[:k]

        if i in topk:
            correct += 1

    return correct / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embeddings_path",
        type=str,
        required=True,
        help="Path to .npz file from compute_embeddings.py",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Force L2 normalization of embeddings",
    )
    args = parser.parse_args()

    print(f"Loading embeddings from {args.embeddings_path}")
    data = np.load(args.embeddings_path, allow_pickle=True)

    img_emb = data["image_embeds"]  # (N, D)
    txt_emb = data["text_embeds"]   # (N, D)

    if args.normalize:
        img_emb = img_emb / np.linalg.norm(img_emb, axis=1, keepdims=True)
        txt_emb = txt_emb / np.linalg.norm(txt_emb, axis=1, keepdims=True)

    print(f"Embeddings shapes: images={img_emb.shape}, texts={txt_emb.shape}")
    
    N = img_emb.shape[0]
    print(f"Computing similarity matrix of size {N} × {N}...")

    # tqdm over rows
    sim_i2t = np.zeros((N, N), dtype=np.float32)
    for i in tqdm(range(N), desc="Computing Image→Text similarity"):
        sim_i2t[i] = img_emb[i] @ txt_emb.T

    sim_t2i = sim_i2t.T  # symmetric reuse

    print("\n=== Retrieval Results ===")

    for k in [1, 5, 10]:
        r_i2t = compute_recall_at_k(sim_i2t, k)
        r_t2i = compute_recall_at_k(sim_t2i, k)

        print(f"R@{k} Image → Text: {r_i2t:.4f}")
        print(f"R@{k} Text  → Image: {r_t2i:.4f}\n")


if __name__ == "__main__":
    main()
