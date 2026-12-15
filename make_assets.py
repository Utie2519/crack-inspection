"""Generate the images used in README.md into assets/.

    python make_assets.py --old-ckpt <DeepCrack-only best.pt> --new-ckpt <mixed best.pt> \
        --deepcrack data/test --crack500 data_crack500/test

Creates:
  assets/example_overlay.jpg   mixed model + measurements on a DeepCrack test photo
  assets/fragment_joining.jpg  same photo: raw components vs. joined cracks
  assets/error_analysis.jpg    CRACK500 photos the DeepCrack-only model misses
  assets/before_after_mix.jpg  photo | truth | DeepCrack-only | mixed training
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from measure import draw_overlay, measure_cracks
from predict import load_model, predict_prob

PANEL_H = 300


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def fit(img, h=PANEL_H):
    return cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)


def row(panels, names):
    parts = []
    for p, n in zip(panels, names):
        if parts:
            parts.append(np.full((PANEL_H, 4, 3), 128, np.uint8))  # grey divider
        parts.append(label(fit(p), n))
    out = np.hstack(parts)
    return np.vstack([out, np.full((4, out.shape[1], 3), 128, np.uint8)])


def gray3(mask):
    return cv2.cvtColor((mask > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)


def mask_path(img_path: Path) -> Path:
    for ext in (".png", ".jpg", ".bmp"):
        p = img_path.parent.parent / "masks" / f"{img_path.stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(img_path)


def iou(pred, gt):
    return (pred & gt).sum() / ((pred | gt).sum() + 1e-7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-ckpt", required=True, help="model trained on DeepCrack only")
    ap.add_argument("--new-ckpt", required=True, help="model trained on DeepCrack + CRACK500")
    ap.add_argument("--deepcrack", default="data/test")
    ap.add_argument("--crack500", default="data_crack500/test")
    ap.add_argument("--example", default="11125-3", help="DeepCrack test image name (no extension)")
    ap.add_argument("--step", type=int, default=10, help="check every Nth CRACK500 image")
    ap.add_argument("--out", default="assets")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    old, tile_old = load_model(args.old_ckpt, dev)
    new, tile_new = load_model(args.new_ckpt, dev)

    def pred(model, tile, bgr):
        return predict_prob(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), tile, dev) > 0.5

    # 1 + 2: example overlay and fragment joining on one DeepCrack photo
    dc = sorted(Path(args.deepcrack, "images").glob(f"{args.example}.*")) or \
        sorted(Path(args.deepcrack, "images").iterdir())
    bgr = cv2.imread(str(dc[0]))
    m = pred(new, tile_new, bgr).astype(np.uint8)
    joined = measure_cracks(m, min_area_px=150, join_gap_px=12)
    cv2.imwrite(str(out / "example_overlay.jpg"),
                row([bgr, draw_overlay(bgr, m, joined)], ["photo", "detected cracks + measurements"]))
    raw = measure_cracks(m, min_area_px=30, join_gap_px=0)
    cv2.imwrite(str(out / "fragment_joining.jpg"),
                row([draw_overlay(bgr, m, raw), draw_overlay(bgr, m, joined)],
                    [f"raw pieces: {len(raw)} cracks", f"joined: {len(joined)} cracks"]))

    # 3 + 4: pick CRACK500 images where mixed training helped most
    scores = []
    for p in sorted(Path(args.crack500, "images").iterdir())[::args.step]:
        img = cv2.imread(str(p))
        gt = cv2.imread(str(mask_path(p)), cv2.IMREAD_GRAYSCALE) > 127
        if gt.sum() < 500:
            continue  # skip images with almost no crack
        po, pn = pred(old, tile_old, img), pred(new, tile_new, img)
        scores.append((iou(pn, gt) - iou(po, gt), iou(po, gt), p, img, gt, po, pn))
    scores.sort(key=lambda s: -s[0])
    print(f"checked {len(scores)} CRACK500 images")

    worst_old = sorted(scores, key=lambda s: s[1])[:3]
    cv2.imwrite(str(out / "error_analysis.jpg"), np.vstack([
        row([s[3], gray3(s[4]), gray3(s[5])], ["photo", "ground truth", f"DeepCrack-only IoU {s[1]:.2f}"])
        for s in worst_old]))

    cv2.imwrite(str(out / "before_after_mix.jpg"), np.vstack([
        row([s[3], gray3(s[4]), gray3(s[5]), gray3(s[6])],
            ["photo", "ground truth", f"DeepCrack-only IoU {s[1]:.2f}", f"mixed IoU {s[1] + s[0]:.2f}"])
        for s in scores[:3]]))

    for f in sorted(out.iterdir()):
        print("saved", f)


if __name__ == "__main__":
    main()
