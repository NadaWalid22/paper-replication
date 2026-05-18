"""
DRIVE dataset download helper.

Usage:
    python data/drive/download.py            # print download instructions
    python data/drive/download.py --dummy    # generate synthetic data for demo
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


INSTRUCTIONS = """
DRIVE Dataset Download Instructions
====================================

Option 1 — Kaggle (recommended):
  1. Install the Kaggle CLI:
       pip install kaggle
  2. Place your kaggle.json API key at ~/.kaggle/kaggle.json
  3. Run:
       kaggle datasets download -d andrewmvd/drive-digital-retinal-images-for-vessel-extraction
       unzip drive-digital-retinal-images-for-vessel-extraction.zip -d data/drive/

  Dataset page:
  https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction

Option 2 — Grand Challenge:
  Register at https://drive.grand-challenge.org/ and download manually.
  Place extracted files so the layout matches:

    data/drive/
      training/
        images/       ← .tif fundus images (01_training.tif … 20_training.tif)
        1st_manual/   ← .gif binary masks  (01_manual1.gif … 20_manual1.gif)
      test/
        images/
        1st_manual/

After download, verify with:
    python train.py --dummy-data  # sanity check with synthetic data
    python train.py               # real training
"""


def generate_dummy_data(root: Path, n_images: int = 5, size: int = 512) -> None:
    """Generate synthetic retinal images and binary vessel masks for demo purposes."""
    rng = np.random.default_rng(42)

    for split in ("training", "test"):
        img_dir = root / split / "images"
        mask_dir = root / split / "1st_manual"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        for i in range(1, n_images + 1):
            # Synthetic fundus: dark greenish background with Gaussian noise
            base = rng.integers(20, 60, size=(size, size, 3), dtype=np.uint8)
            base[..., 1] = np.clip(base[..., 1] + 30, 0, 255)  # greenish channel boost

            # Draw a few bright vessel-like streaks
            for _ in range(rng.integers(5, 12)):
                x0, y0 = rng.integers(0, size, 2)
                x1, y1 = rng.integers(0, size, 2)
                thickness = int(rng.integers(1, 4))
                color = (
                    int(rng.integers(180, 255)),
                    int(rng.integers(180, 255)),
                    int(rng.integers(180, 255)),
                )
                import cv2
                cv2.line(base, (x0, y0), (x1, y1), color, thickness)

            img = Image.fromarray(base.astype(np.uint8), mode="RGB")
            img.save(img_dir / f"{i:02d}_dummy.png")

            # Binary mask: thin bright lines as vessel ground truth
            mask_arr = np.zeros((size, size), dtype=np.uint8)
            for _ in range(rng.integers(3, 8)):
                x0, y0 = rng.integers(0, size, 2)
                x1, y1 = rng.integers(0, size, 2)
                import cv2
                cv2.line(mask_arr, (x0, y0), (x1, y1), 255, int(rng.integers(1, 3)))

            mask = Image.fromarray(mask_arr, mode="L")
            mask.save(mask_dir / f"{i:02d}_dummy_mask.png")

    print(f"Generated {n_images} dummy images + masks in {root}/training/ and {root}/test/")
    print("Run training with:  python train.py --dummy-data")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DRIVE dataset helper — download instructions or generate dummy data."
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Generate synthetic images and masks for demo (no real data required).",
    )
    parser.add_argument(
        "--n-images",
        type=int,
        default=5,
        help="Number of dummy images to generate per split (default: 5).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Spatial size of generated dummy images (default: 512).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Root directory for data (default: data/drive/ relative to repo root).",
    )
    args = parser.parse_args()

    # Resolve output directory relative to repo root (two levels up from this file)
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    default_data_dir = repo_root / "data" / "drive"
    data_dir = Path(args.output_dir) if args.output_dir else default_data_dir

    if args.dummy:
        try:
            import cv2  # noqa: F401
        except ImportError:
            print("opencv-python-headless is required for dummy data generation.")
            print("Install with:  pip install opencv-python-headless")
            sys.exit(1)
        generate_dummy_data(data_dir, n_images=args.n_images, size=args.size)
    else:
        print(INSTRUCTIONS)


if __name__ == "__main__":
    main()
