import argparse
import os
import subprocess
import sys


def run(cmd_list, cwd=None):
    """
    Small helper to run a subprocess and stream output.
    """
    print("\n======================================")
    print("Running:", " ".join(cmd_list))
    print("======================================\n")
    result = subprocess.run(cmd_list, cwd=cwd)
    if result.returncode != 0:
        print(f"❌ Command failed with code {result.returncode}")
        sys.exit(result.returncode)


def parse_args():
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: train → embeddings → retrieval"
    )

    # General
    parser.add_argument("--dataset_name", type=str, default="jxie/coco_captions")
    parser.add_argument("--train_split", type=str, default="train[:20000]")
    parser.add_argument("--eval_split", type=str, default="validation[:5000]")

    # Training hyperparams
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--grad_accum_steps", type=int, default=16)
    parser.add_argument("--max_samples", type=int, default=20000)

    # Embedding / eval hyperparams
    parser.add_argument("--eval_batch_size", type=int, default=64)

    # Paths
    parser.add_argument("--output_dir", type=str, default="vit_bert_coco_sigmoid_bs32_ep1")
    parser.add_argument("--embeddings_path", type=str, default="embeddings/vit_bert_coco_val5k_embeds.npz")

    # Steps toggles
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training step and reuse existing checkpoint")
    parser.add_argument("--skip_embed", action="store_true",
                        help="Skip embedding step and reuse existing .npz")

    return parser.parse_args()


def main():
    args = parse_args()

    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

    # Make sure embeddings folder exists
    emb_dir = os.path.dirname(args.embeddings_path)
    if emb_dir and not os.path.exists(os.path.join(PROJECT_ROOT, emb_dir)):
        os.makedirs(os.path.join(PROJECT_ROOT, emb_dir), exist_ok=True)

    # 1. TRAINING
    if not args.skip_train:
        train_cmd = [
            sys.executable,  # uses current python, e.g. .venv\Scripts\python.exe
            "train_vit_bert_coco_sigmoid.py",
            "--dataset_name", args.dataset_name,
            "--train_split", args.train_split,
            "--batch_size", str(args.batch_size),
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--grad_accum_steps", str(args.grad_accum_steps),
            "--max_samples", str(args.max_samples),
            "--output_dir", args.output_dir,
        ]
        run(train_cmd, cwd=PROJECT_ROOT)
    else:
        print("\n⚠️ Skipping training (skip_train=True)\n")

    # Assume checkpoint is epoch_1.pt (you can change if you train more epochs)
    checkpoint_path = os.path.join(args.output_dir, "epoch_1.pt")
    if not os.path.exists(os.path.join(PROJECT_ROOT, checkpoint_path)):
        print(f"\n❌ Checkpoint not found: {checkpoint_path}")
        print("   Make sure training finished and the file exists, or disable --skip_train.\n")
        sys.exit(1)

    # 2. COMPUTE EMBEDDINGS
    if not args.skip_embed:
        compute_cmd = [
            sys.executable,
            os.path.join("evaluation", "compute_embeddings.py"),
            "--checkpoint", checkpoint_path,
            "--output_path", args.embeddings_path,
            "--eval_split", args.eval_split,
            "--batch_size", str(args.eval_batch_size),
        ]
        run(compute_cmd, cwd=PROJECT_ROOT)
    else:
        print("\n⚠️ Skipping embedding (skip_embed=True)\n")

    # Check embeddings file
    if not os.path.exists(os.path.join(PROJECT_ROOT, args.embeddings_path)):
        print(f"\n❌ Embeddings file not found: {args.embeddings_path}")
        print("   Make sure compute_embeddings.py ran successfully, or disable --skip_embed.\n")
        sys.exit(1)

    # 3. RETRIEVAL EVALUATION
    eval_cmd = [
        sys.executable,
        os.path.join("evaluation", "eval_retrieval.py"),
        "--embeddings_path", args.embeddings_path,
    ]
    run(eval_cmd, cwd=PROJECT_ROOT)

    print("\n🎉 Pipeline finished: train → embeddings → retrieval done.\n")


if __name__ == "__main__":
    main()
