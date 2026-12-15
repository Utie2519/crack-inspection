"""Train a crack segmentation model.

Example (Kaggle / Colab GPU):
    python train.py --data data --arch unet --encoder resnet34 --epochs 40

Compare models for your results table by changing --arch/--encoder, e.g.
    --arch unet --encoder resnet34
    --arch unetplusplus --encoder efficientnet-b3
    --arch segformer --encoder mit_b2
"""
import argparse
import csv
import json
import time
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CrackDataset, eval_transforms, train_transforms

ARCHS = {
    "unet": smp.Unet,
    "unetplusplus": smp.UnetPlusPlus,
    "deeplabv3plus": smp.DeepLabV3Plus,
    "fpn": smp.FPN,
    "segformer": getattr(smp, "Segformer", None),
}


def build_model(arch: str, encoder: str, pretrained: bool = True) -> torch.nn.Module:
    cls = ARCHS.get(arch)
    if cls is None:
        raise ValueError(f"Unknown or unavailable arch '{arch}'. Options: {list(ARCHS)}")
    return cls(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
               in_channels=3, classes=1)


@torch.no_grad()
def evaluate(model, loader, device, thr: float = 0.5) -> dict:
    """Dataset-level IoU, F1, precision, recall for the crack class."""
    model.eval()
    tp = fp = fn = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = (torch.sigmoid(model(x)) > thr).float()
        tp += (pred * y).sum().item()
        fp += (pred * (1 - y)).sum().item()
        fn += ((1 - pred) * y).sum().item()
    eps = 1e-7
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "iou": tp / (tp + fp + fn + eps),
        "f1": 2 * precision * recall / (precision + recall + eps),
        "precision": precision,
        "recall": recall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(args.out) / f"{args.arch}_{args.encoder}_{time.strftime('%m%d-%H%M')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    train_ds = CrackDataset(Path(args.data) / "train", train_transforms(args.size))
    val_ds = CrackDataset(Path(args.data) / "val", eval_transforms(args.size))
    train_dl = DataLoader(train_ds, args.bs, shuffle=True, num_workers=args.workers, drop_last=True)
    val_dl = DataLoader(val_ds, args.bs, num_workers=args.workers)
    print(f"train {len(train_ds)} | val {len(val_ds)} | device {device}")

    model = build_model(args.arch, args.encoder, not args.no_pretrained).to(device)

    # Cracks are thin: often <5% of pixels. Dice handles that imbalance,
    # BCE keeps training stable early on.
    dice = smp.losses.DiceLoss("binary")
    bce = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best_iou, log_rows = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in tqdm(train_dl, desc=f"epoch {epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                logits = model(x)
                loss = dice(logits, y) + bce(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()

        m = evaluate(model, val_dl, device)
        row = {"epoch": epoch, "loss": total / len(train_dl), **m}
        log_rows.append(row)
        print(f"epoch {epoch:3d} loss {row['loss']:.4f} IoU {m['iou']:.4f} F1 {m['f1']:.4f}")
        if m["iou"] > best_iou:
            best_iou = m["iou"]
            torch.save({"arch": args.arch, "encoder": args.encoder, "size": args.size,
                        "state_dict": model.state_dict()}, run_dir / "best.pt")

    with open(run_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
        w.writeheader()
        w.writerows(log_rows)
    print(f"best val IoU {best_iou:.4f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
