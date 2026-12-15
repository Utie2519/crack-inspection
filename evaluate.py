"""Evaluate a checkpoint on a test split - including a *different* dataset.

The cross-dataset check is the interesting result for your write-up:
    python evaluate.py --ckpt runs/.../best.pt --data data/test              # same dataset
    python evaluate.py --ckpt runs/.../best.pt --data data_deepcrack/test    # unseen dataset
"""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from dataset import CrackDataset, eval_transforms
from predict import load_model
from train import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="split folder with images/ and masks/")
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, size = load_model(args.ckpt, device)
    dl = DataLoader(CrackDataset(args.data, eval_transforms(size)), batch_size=8)
    print(json.dumps({k: round(v, 4) for k, v in evaluate(model, dl, device, args.thr).items()}, indent=2))


if __name__ == "__main__":
    main()
