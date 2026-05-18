"""
Evaluation metrics for binary segmentation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def compute_metrics(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute pixel-level segmentation metrics for binary predictions.

    Args:
        pred_logits: Raw logits, shape (B, 1, H, W).
        target:      Binary float masks, shape (B, 1, H, W), values in {0, 1}.
        threshold:   Decision threshold applied after sigmoid.

    Returns:
        Dict with keys: dice, iou, sensitivity, specificity, accuracy.
    """
    pred_prob = torch.sigmoid(pred_logits)
    pred_bin = (pred_prob >= threshold).float()

    pred_flat = pred_bin.reshape(-1)
    target_flat = target.reshape(-1)

    tp = (pred_flat * target_flat).sum()
    fp = (pred_flat * (1.0 - target_flat)).sum()
    fn = ((1.0 - pred_flat) * target_flat).sum()
    tn = ((1.0 - pred_flat) * (1.0 - target_flat)).sum()

    smooth = 1e-7

    dice = (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    sensitivity = (tp + smooth) / (tp + fn + smooth)  # recall / true positive rate
    specificity = (tn + smooth) / (tn + fp + smooth)  # true negative rate
    accuracy = (tp + tn + smooth) / (tp + tn + fp + fn + smooth)

    return {
        "dice": dice.item(),
        "iou": iou.item(),
        "sensitivity": sensitivity.item(),
        "specificity": specificity.item(),
        "accuracy": accuracy.item(),
    }


@torch.no_grad()
def compute_auc(model: torch.nn.Module, dataloader: DataLoader, device: torch.device) -> float:
    """Compute pixel-level AUC-ROC across the full dataset.

    Collects sigmoid probabilities and binary targets for all pixels, then
    computes the area under the ROC curve using scikit-learn.

    Args:
        model:      Trained UNet (or any model returning logits of shape (B,1,H,W)).
        dataloader: DataLoader yielding (image, mask) pairs.
        device:     Device to run inference on.

    Returns:
        AUC-ROC score as a float in [0, 1].
    """
    from sklearn.metrics import roc_auc_score

    model.eval()
    all_probs: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for images, masks in dataloader:
        images = images.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu()
        all_probs.append(probs.reshape(-1))
        all_targets.append(masks.reshape(-1))

    probs_np = torch.cat(all_probs).numpy()
    targets_np = torch.cat(all_targets).numpy().astype(int)

    return float(roc_auc_score(targets_np, probs_np))
