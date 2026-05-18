"""
Visualization utilities for segmentation results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def overlay_prediction(
    image: np.ndarray,
    mask_true: np.ndarray,
    mask_pred: np.ndarray,
) -> np.ndarray:
    """Create a colour-coded overlay of segmentation errors on the input image.

    Colour coding:
        Green  — true positive  (predicted vessel, correct)
        Red    — false positive (predicted vessel, wrong)
        Blue   — false negative (missed vessel)

    Args:
        image:     RGB image as uint8 array of shape (H, W, 3).
        mask_true: Binary ground-truth mask, shape (H, W), values in {0, 1}.
        mask_pred: Binary predicted mask, shape (H, W), values in {0, 1}.

    Returns:
        RGB overlay array of shape (H, W, 3), dtype uint8.
    """
    image = image.copy()
    if image.dtype != np.uint8:
        image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)

    mask_true = mask_true.astype(bool)
    mask_pred = mask_pred.astype(bool)

    tp = mask_true & mask_pred
    fp = (~mask_true) & mask_pred
    fn = mask_true & (~mask_pred)

    alpha = 0.6
    overlay = image.copy().astype(np.float32)

    # Green: true positive
    overlay[tp] = overlay[tp] * (1 - alpha) + np.array([0, 255, 0], dtype=np.float32) * alpha
    # Red: false positive
    overlay[fp] = overlay[fp] * (1 - alpha) + np.array([255, 0, 0], dtype=np.float32) * alpha
    # Blue: false negative
    overlay[fn] = overlay[fn] * (1 - alpha) + np.array([0, 0, 255], dtype=np.float32) * alpha

    return np.clip(overlay, 0, 255).astype(np.uint8)


def plot_segmentation_grid(
    images: list[np.ndarray],
    masks_true: list[np.ndarray],
    masks_pred: list[np.ndarray],
    n: int = 4,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot a grid of n examples: input | ground truth | prediction | overlay.

    Args:
        images:      List of RGB images as uint8 arrays (H, W, 3).
        masks_true:  List of binary ground-truth masks (H, W).
        masks_pred:  List of binary predicted masks (H, W).
        n:           Number of examples to show (min of n and len(images)).
        save_path:   If provided, save the figure to this path.

    Returns:
        Matplotlib Figure.
    """
    n = min(n, len(images))
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))

    if n == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Input Image", "Ground Truth", "Prediction", "Overlay (G=TP, R=FP, B=FN)"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight="bold", pad=8)

    for row in range(n):
        img = images[row]
        gt = masks_true[row]
        pred = masks_pred[row]
        ov = overlay_prediction(img, gt, pred)

        axes[row, 0].imshow(img)
        axes[row, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[row, 3].imshow(ov)

        for col in range(4):
            axes[row, col].axis("off")

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
