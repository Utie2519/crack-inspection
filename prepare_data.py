"""Arrange a downloaded crack dataset into data/{train,val,test}/{images,masks}.

Point it at the folder that holds the images and the folder that holds the
masks (they can be the same folder). Masks are matched to images by name,
after stripping common suffixes such as "_mask" or "_label".

    python prepare_data.py --images raw/CRACK500/images --masks raw/CRACK500/masks --out data
    python prepare_data.py --images raw/DeepCrack/test_img --masks raw/DeepCrack/test_lab \
        --out data_deepcrack --split 0 0 1     # whole set as a test set (cross-dataset check)
"""
import argparse
import random
import re
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SUFFIX = re.compile(r"(_mask|_label|_lab|_gt|_seg)$", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--split", type=float, nargs=3, default=[0.7, 0.15, 0.15],
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    img_dir, mask_dir = Path(args.images), Path(args.masks)
    masks = {SUFFIX.sub("", p.stem): p for p in mask_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    pairs = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS or SUFFIX.search(p.stem):
            continue
        m = masks.get(p.stem)
        if m is not None and m != p:
            pairs.append((p, m))
    if not pairs:
        raise SystemExit("No image/mask pairs matched. Check the folder names and file names.")

    random.Random(args.seed).shuffle(pairs)
    total = sum(args.split)
    n_tr = int(len(pairs) * args.split[0] / total)
    n_va = int(len(pairs) * args.split[1] / total)
    splits = {"train": pairs[:n_tr], "val": pairs[n_tr:n_tr + n_va], "test": pairs[n_tr + n_va:]}

    for name, items in splits.items():
        if not items:
            continue
        (Path(args.out) / name / "images").mkdir(parents=True, exist_ok=True)
        (Path(args.out) / name / "masks").mkdir(parents=True, exist_ok=True)
        for img, mask in items:
            shutil.copy(img, Path(args.out) / name / "images" / img.name)
            shutil.copy(mask, Path(args.out) / name / "masks" / f"{img.stem}{mask.suffix}")
        print(f"{name}: {len(items)}")


if __name__ == "__main__":
    main()
