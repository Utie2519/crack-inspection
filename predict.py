"""Run a trained model on photos and produce a crack report.

Examples
    # scale from a known camera distance (drone/phone held at fixed distance)
    python predict.py --ckpt runs/.../best.pt --input photos/ --out report/ \
        --distance-mm 1000 --focal-mm 4.5 --sensor-width-mm 6.17

    # or give mm-per-pixel directly (e.g. measured from a ruler in the shot)
    python predict.py --ckpt runs/.../best.pt --input wall.jpg --mm-per-px 0.25

Outputs per image: <name>_overlay.jpg, <name>_mask.png, and one report.csv.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import IMG_EXTS, MEAN, STD
from measure import cracks_to_rows, draw_overlay, gsd_from_camera, measure_cracks
from train import build_model


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device)
    model = build_model(ck["arch"], ck["encoder"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck["size"]


@torch.no_grad()
def predict_prob(model, image_rgb: np.ndarray, tile: int, device: str,
                 overlap: int = 64) -> np.ndarray:
    """Sliding-window prediction at full resolution.

    Resizing a large photo down to the model size erases thin cracks, so we
    tile the image instead and average overlapping tiles.
    """
    h, w = image_rgb.shape[:2]
    ph, pw = max(h, tile), max(w, tile)
    img = cv2.copyMakeBorder(image_rgb, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)
    x = (img.astype(np.float32) / 255 - MEAN) / STD
    prob = np.zeros((ph, pw), np.float32)
    count = np.zeros((ph, pw), np.float32)
    step = tile - overlap
    ys = list(range(0, ph - tile + 1, step)) or [0]
    xs = list(range(0, pw - tile + 1, step)) or [0]
    if ys[-1] != ph - tile:
        ys.append(ph - tile)
    if xs[-1] != pw - tile:
        xs.append(pw - tile)
    for yy in ys:
        for xx in xs:
            patch = torch.from_numpy(x[yy:yy + tile, xx:xx + tile].transpose(2, 0, 1)).float()[None]
            p = torch.sigmoid(model(patch.to(device)))[0, 0].cpu().numpy()
            prob[yy:yy + tile, xx:xx + tile] += p
            count[yy:yy + tile, xx:xx + tile] += 1
    return (prob / count)[:h, :w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--out", default="report")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=30)
    ap.add_argument("--join-gap", type=int, default=12, help="join crack pieces closer than this (px); 0 = off")
    ap.add_argument("--mm-per-px", type=float)
    ap.add_argument("--distance-mm", type=float, help="camera-to-surface distance")
    ap.add_argument("--focal-mm", type=float)
    ap.add_argument("--sensor-width-mm", type=float)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tile = load_model(args.ckpt, device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    src = Path(args.input)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    rows = []
    for f in files:
        bgr = cv2.imread(str(f))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mm_per_px = args.mm_per_px
        if mm_per_px is None and args.distance_mm and args.focal_mm and args.sensor_width_mm:
            mm_per_px = gsd_from_camera(args.distance_mm, args.focal_mm,
                                        args.sensor_width_mm, bgr.shape[1])
        mask = (predict_prob(model, rgb, tile, device) > args.thr).astype(np.uint8)
        cracks = measure_cracks(mask, mm_per_px, args.min_area, args.join_gap)
        cv2.imwrite(str(out / f"{f.stem}_mask.png"), mask * 255)
        cv2.imwrite(str(out / f"{f.stem}_overlay.jpg"), draw_overlay(bgr, mask, cracks))
        for r in cracks_to_rows(cracks):
            rows.append({"image": f.name, "mm_per_px": mm_per_px, **r})
        print(f"{f.name}: {len(cracks)} cracks")

    if rows:
        with open(out / "report.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
