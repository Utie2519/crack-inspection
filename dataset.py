"""Crack segmentation dataset.

Expected layout (one folder per split):

    data/
      train/images/xxx.jpg   train/masks/xxx.png
      val/images/...         val/masks/...
      test/images/...        test/masks/...

A mask has the same file stem as its image. Crack pixels are white (>127),
background is black. CRACK500 and DeepCrack can both be arranged this way
with prepare_data.py.
"""
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def train_transforms(size: int = 448) -> A.Compose:
    # Augmentations chosen to mimic real inspection photos: lighting changes,
    # shadows, blur from drone motion, different angles.
    return A.Compose([
        A.RandomResizedCrop(size=(size, size), scale=(0.5, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(0.3, 0.3, p=0.7),
        A.HueSaturationValue(10, 20, 10, p=0.3),
        A.OneOf([A.MotionBlur(blur_limit=5), A.GaussianBlur(blur_limit=(3, 5))], p=0.3),
        A.RandomShadow(p=0.2),
        A.GaussNoise(p=0.2),
        A.Normalize(MEAN, STD),
    ])


def eval_transforms(size: int = 448) -> A.Compose:
    return A.Compose([A.Resize(size, size), A.Normalize(MEAN, STD)])


def find_mask(mask_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".bmp", ".tif"):
        p = mask_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


class CrackDataset(Dataset):
    def __init__(self, split_dir: str | Path, transforms: A.Compose):
        split_dir = Path(split_dir)
        img_dir, mask_dir = split_dir / "images", split_dir / "masks"
        self.pairs = []
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            m = find_mask(mask_dir, img.stem)
            if m is not None:
                self.pairs.append((img, m))
        if not self.pairs:
            raise FileNotFoundError(f"No image/mask pairs found in {split_dir}")
        self.tf = transforms

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i):
        img_p, mask_p = self.pairs[i]
        img = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        mask = (cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        out = self.tf(image=img, mask=mask)
        x = torch.from_numpy(out["image"].transpose(2, 0, 1)).float()
        y = torch.from_numpy(out["mask"][None]).float()
        return x, y
