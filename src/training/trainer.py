"""
Training loop for U-Net segmentation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import BCEDiceLoss, DiceLoss
from ..evaluation.metrics import compute_metrics


class Trainer:
    """Manages the full training loop for U-Net.

    Args:
        model:        Instantiated UNet.
        train_loader: DataLoader for training split.
        val_loader:   DataLoader for validation split.
        config:       Parsed YAML config dict.
        device:       torch.device to train on.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        train_cfg = config["training"]
        log_cfg = config["logging"]

        self.optimizer = Adam(
            model.parameters(),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
        )
        self.loss_fn = self._build_loss(train_cfg.get("loss", "combined"))
        self.patience = train_cfg["patience"]
        self.log_every = log_cfg.get("log_every", 5)

        ckpt_dir = Path(log_cfg.get("checkpoint_dir", "results/checkpoints/"))
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_ckpt_path = ckpt_dir / "best_model.pt"

    def _build_loss(self, loss_name: str) -> nn.Module:
        if loss_name == "bce":
            return nn.BCEWithLogitsLoss()
        elif loss_name == "dice":
            return DiceLoss()
        elif loss_name == "combined":
            return BCEDiceLoss()
        else:
            raise ValueError(f"Unknown loss '{loss_name}'. Choose: bce | dice | combined")

    def train(self, n_epochs: int) -> dict[str, list[float]]:
        """Run the full training loop.

        Args:
            n_epochs: Number of epochs to train.

        Returns:
            History dict with keys: train_loss, val_loss, val_dice, val_iou.
            Each value is a list of length n_epochs.
        """
        scheduler = CosineAnnealingLR(self.optimizer, T_max=n_epochs, eta_min=1e-6)

        history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_dice": [],
            "val_iou": [],
        }

        best_val_dice = 0.0
        epochs_without_improvement = 0

        for epoch in range(1, n_epochs + 1):
            train_loss = self._train_epoch()
            val_loss, val_metrics = self._val_epoch()

            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_dice"].append(val_metrics["dice"])
            history["val_iou"].append(val_metrics["iou"])

            if epoch % self.log_every == 0 or epoch == 1:
                print(
                    f"Epoch {epoch:>4d}/{n_epochs} | "
                    f"train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | "
                    f"val_dice={val_metrics['dice']:.4f} | "
                    f"val_iou={val_metrics['iou']:.4f}"
                )

            # Early stopping & checkpointing on best val Dice
            if val_metrics["dice"] > best_val_dice:
                best_val_dice = val_metrics["dice"]
                epochs_without_improvement = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_dice": best_val_dice,
                        "config": self.config,
                    },
                    self.best_ckpt_path,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    print(
                        f"\nEarly stopping at epoch {epoch} "
                        f"(no val Dice improvement for {self.patience} epochs)."
                    )
                    break

        print(f"\nBest val Dice: {best_val_dice:.4f} | Checkpoint: {self.best_ckpt_path}")
        return history

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0

        for images, masks in tqdm(self.train_loader, desc="  train", leave=False):
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.loss_fn(logits, masks)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def _val_epoch(self) -> tuple[float, dict[str, float]]:
        self.model.eval()
        total_loss = 0.0
        all_logits: list[torch.Tensor] = []
        all_masks: list[torch.Tensor] = []

        for images, masks in tqdm(self.val_loader, desc="  val  ", leave=False):
            images = images.to(self.device)
            masks = masks.to(self.device)

            logits = self.model(images)
            loss = self.loss_fn(logits, masks)
            total_loss += loss.item()

            all_logits.append(logits.cpu())
            all_masks.append(masks.cpu())

        avg_loss = total_loss / len(self.val_loader)
        all_logits_t = torch.cat(all_logits, dim=0)
        all_masks_t = torch.cat(all_masks, dim=0)
        metrics = compute_metrics(all_logits_t, all_masks_t)

        return avg_loss, metrics
