"""
DRIVE retinal vessel segmentation dataset.

Expected directory layout:
    data/drive/
      training/
        images/       ← .tif (or .png for dummy data)
        1st_manual/   ← .gif (or .png for dummy data)
      test/
        images/
        1st_manual/
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class DRIVEDataset(Dataset):
    """PyTorch Dataset for the DRIVE retinal vessel segmentation dataset.

    Args:
        data_dir:   Root directory containing training/ and test/ subdirs.
        split:      One of 'train', 'val', or 'test'. 'train' and 'val' both
                    source from training/images; 'test' sources from test/images.
        transform:  Albumentations transform pipeline. If None, applies only
                    resize + normalize + ToTensor.
        image_size: Target square spatial size after resizing.
        train_split: Fraction of training images used for training vs. validation.
        seed:       Random seed for train/val split reproducibility.
    """

    IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    MASK_EXTENSIONS = (".gif", ".png", ".tif", ".tiff")

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        transform: Optional[A.Compose] = None,
        image_size: int = 512,
        train_split: float = 0.8,
        seed: int = 42,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'")

        self.data_dir = Path(data_dir)
        self.split = split
        self.image_size = image_size
        self.transform = transform or get_transforms(split, image_size)

        if split in ("train", "val"):
            img_dir = self.data_dir / "training" / "images"
            mask_dir = self.data_dir / "training" / "1st_manual"
        else:
            img_dir = self.data_dir / "test" / "images"
            mask_dir = self.data_dir / "test" / "1st_manual"

        image_paths = sorted(
            p for p in img_dir.iterdir()
            if p.suffix.lower() in self.IMAGE_EXTENSIONS
        )

        if not image_paths:
            raise FileNotFoundError(
                f"No images found in {img_dir}. "
                "Run 'python data/drive/download.py --dummy' to generate synthetic data."
            )

        mask_paths = self._match_masks(image_paths, mask_dir)

        if split in ("train", "val"):
            rng = np.random.default_rng(seed)
            indices = rng.permutation(len(image_paths))
            n_train = max(1, int(len(image_paths) * train_split))
            train_idx = indices[:n_train]
            val_idx = indices[n_train:]
            chosen = train_idx if split == "train" else val_idx
            image_paths = [image_paths[i] for i in chosen]
            mask_paths = [mask_paths[i] for i in chosen]

        self.image_paths = image_paths
        self.mask_paths = mask_paths

    def _match_masks(
        self, image_paths: list[Path], mask_dir: Path
    ) -> list[Path]:
        """Find a corresponding mask for each image, tolerating extension differences."""
        mask_paths: list[Path] = []
        available = list(mask_dir.iterdir())

        for img_path in image_paths:
            stem = img_path.stem
            matched: Optional[Path] = None

            # Try exact stem match first
            for ext in self.MASK_EXTENSIONS:
                candidate = mask_dir / (stem + ext)
                if candidate.exists():
                    matched = candidate
                    break

            # Fuzzy: find any mask file whose stem starts with the numeric prefix
            if matched is None:
                prefix = "".join(c for c in stem if c.isdigit())
                for p in available:
                    if prefix and p.stem.startswith(prefix) and p.suffix.lower() in self.MASK_EXTENSIONS:
                        matched = p
                        break

            if matched is None:
                raise FileNotFoundError(
                    f"Could not find a mask for image '{img_path.name}' in {mask_dir}"
                )
            mask_paths.append(matched)

        return mask_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        image_np = np.array(image, dtype=np.uint8)
        mask_np = np.array(mask, dtype=np.uint8)

        # Binarize mask: any nonzero pixel → 1
        mask_np = (mask_np > 0).astype(np.uint8)

        augmented = self.transform(image=image_np, mask=mask_np)
        image_tensor: torch.Tensor = augmented["image"]           # (3, H, W) float32
        mask_tensor: torch.Tensor = augmented["mask"].float()     # (H, W) float32

        # Ensure mask has channel dimension: (1, H, W)
        if mask_tensor.ndim == 2:
            mask_tensor = mask_tensor.unsqueeze(0)

        return image_tensor, mask_tensor


def get_transforms(split: str, image_size: int = 512) -> A.Compose:
    """Return an Albumentations transform pipeline for the given split.

    Train augmentations approximate the elastic deformations described in the paper,
    supplemented with standard geometric augmentations.

    Args:
        split:      'train', 'val', or 'test'.
        image_size: Target square output size.

    Returns:
        A.Compose pipeline that accepts keyword arguments image= and mask=.
    """
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)

    if split == "train":
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ElasticTransform(
                    alpha=120,
                    sigma=120 * 0.05,
                    p=0.3,
                ),
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
                A.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.4
                ),
                A.Normalize(mean=imagenet_mean, std=imagenet_std),
                ToTensorV2(),
            ]
        )
    else:
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.Normalize(mean=imagenet_mean, std=imagenet_std),
                ToTensorV2(),
            ]
        )
