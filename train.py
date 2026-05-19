#!/usr/bin/env python3
"""
Train U-Net on the DRIVE retinal vessel segmentation dataset.

Usage:
    python train.py                          # default config
    python train.py --epochs 50 --lr 1e-3
    python train.py --no-batchnorm           # strict paper replication mode
    python train.py --dummy-data             # runs on generated synthetic data
    python train.py --loss dice              # bce | dice | combined
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# Make src/ importable when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.model import UNet
from src.preprocessing import DRIVEDataset, get_transforms
from src.training import Trainer
from src.evaluation.metrics import compute_metrics, compute_auc
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train U-Net on DRIVE retinal vessel segmentation."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to YAML config (default: configs/training_config.yaml).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument(
        "--batch-size", type=int, default=None, dest="batch_size", help="Override batch size."
    )
    parser.add_argument(
        "--loss",
        type=str,
        choices=["bce", "dice", "combined"],
        default=None,
        help="Override loss function.",
    )
    parser.add_argument(
        "--no-batchnorm",
        action="store_true",
        help="Disable batch normalisation (strict paper replication mode).",
    )
    parser.add_argument(
        "--dummy-data",
        action="store_true",
        help="Generate and use synthetic data instead of real DRIVE images.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override: cpu | cuda | mps.",
    )
    return parser.parse_args()


def resolve_device(cfg_device: str, override: str | None) -> torch.device:
    target = override or cfg_device
    if target == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(target)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_generate_dummy_data(data_dir: Path) -> None:
    """Generate dummy data if it does not already exist."""
    img_dir = data_dir / "training" / "images"
    if img_dir.exists() and any(img_dir.iterdir()):
        return

    print("Generating dummy data for smoke-test...")
    import subprocess
    script = Path(__file__).resolve().parent / "data" / "drive" / "download.py"
    subprocess.run(
        [sys.executable, str(script), "--dummy", "--output-dir", str(data_dir)],
        check=True,
    )


def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # CLI overrides
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.loss is not None:
        config["training"]["loss"] = args.loss
    if args.no_batchnorm:
        config["model"]["use_batchnorm"] = False

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    seed = train_cfg.get("seed", 42)
    set_seed(seed)

    device = resolve_device(train_cfg.get("device", "auto"), args.device)
    print(f"Device: {device}")

    data_dir = Path(data_cfg["data_dir"])
    if args.dummy_data:
        maybe_generate_dummy_data(data_dir)

    image_size = data_cfg["image_size"]
    train_split = data_cfg.get("train_split", 0.8)

    train_dataset = DRIVEDataset(
        data_dir=data_dir,
        split="train",
        transform=get_transforms("train", image_size) if data_cfg.get("augment", True) else get_transforms("val", image_size),
        image_size=image_size,
        train_split=train_split,
        seed=seed,
    )
    val_dataset = DRIVEDataset(
        data_dir=data_dir,
        split="val",
        transform=get_transforms("val", image_size),
        image_size=image_size,
        train_split=train_split,
        seed=seed,
    )

    batch_size = train_cfg["batch_size"]
    n_workers = 0 if device.type == "mps" else 2
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = UNet(
        in_channels=3,
        out_channels=1,
        base_channels=model_cfg["base_channels"],
        depth=model_cfg["depth"],
        use_batchnorm=model_cfg.get("use_batchnorm", True),
        dropout=model_cfg.get("dropout", 0.0),
    )

    n_params = model.count_parameters()
    print(f"Model: U-Net | Parameters: {n_params:,}")
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    print(f"Loss: {train_cfg['loss']} | Epochs: {train_cfg['epochs']}")
    if not model_cfg.get("use_batchnorm", True):
        print("[Strict replication mode: BatchNorm disabled]")
    print()

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )

    history = trainer.train(n_epochs=train_cfg["epochs"])

    # Load best checkpoint for final evaluation
    ckpt_path = Path(config["logging"]["checkpoint_dir"]) / "best_model.pt"
    if ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"\nLoaded best checkpoint from epoch {checkpoint['epoch']}")

    # Final evaluation on val set
    model.eval()
    all_logits = []
    all_masks = []
    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            logits = model(images).cpu()
            all_logits.append(logits)
            all_masks.append(masks)

    all_logits_t = torch.cat(all_logits)
    all_masks_t = torch.cat(all_masks)
    final_metrics = compute_metrics(all_logits_t, all_masks_t)

    try:
        auc = compute_auc(model, val_loader, device)
        final_metrics["auc"] = auc
    except Exception:
        final_metrics["auc"] = float("nan")

    print("\n" + "=" * 50)
    print("Final Validation Metrics")
    print("=" * 50)
    print(f"  Dice:        {final_metrics['dice']:.4f}")
    print(f"  IoU:         {final_metrics['iou']:.4f}")
    print(f"  Sensitivity: {final_metrics['sensitivity']:.4f}")
    print(f"  Specificity: {final_metrics['specificity']:.4f}")
    print(f"  Accuracy:    {final_metrics['accuracy']:.4f}")
    print(f"  AUC-ROC:     {final_metrics['auc']:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
