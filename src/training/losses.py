"""
Loss functions for binary segmentation.

Dice loss reference: Milletari et al., V-Net (2016), https://arxiv.org/abs/1606.04797
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation.

    Applies sigmoid internally so the caller passes raw logits.
    smooth=1.0 avoids division by zero on empty masks.

    Loss = 1 - (2 * |X ∩ Y| + smooth) / (|X| + |Y| + smooth)
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_logits: Raw logits, shape (B, 1, H, W).
            target:      Binary float masks, shape (B, 1, H, W), values in {0, 1}.

        Returns:
            Scalar Dice loss.
        """
        pred = torch.sigmoid(pred_logits)
        pred_flat = pred.reshape(pred.size(0), -1)
        target_flat = target.reshape(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice_score.mean()


class BCEDiceLoss(nn.Module):
    """Combined BCE + Dice loss with equal weighting.

    BCE provides per-pixel gradient signal (important early in training);
    Dice directly optimizes the evaluation metric and handles class imbalance.

    Loss = 0.5 * BCE(logits, target) + 0.5 * DiceLoss(logits, target)
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_logits: Raw logits, shape (B, 1, H, W).
            target:      Binary float masks, shape (B, 1, H, W).

        Returns:
            Scalar combined loss.
        """
        return 0.5 * self.bce(pred_logits, target) + 0.5 * self.dice(pred_logits, target)
