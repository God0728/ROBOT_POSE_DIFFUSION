"""
Robot Pose Diffusion - Training Script

Train the diffusion model on robot balance pose data.

Usage:
    python scripts/train.py --config configs/default.yaml --data data/synthetic_balance_poses.json

    # Override config values via CLI
    python scripts/train.py --config configs/default.yaml \
        --data data/synthetic_balance_poses.json \
        --epochs 500 --batch_size 128 --lr 0.0002
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import random_split
import yaml
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import RobotPoseDataset, PoseNormalizer, create_dataloader
from models.diffusion import PoseDiffusionModel


def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_condition_masks(batch_size: int, num_effectors: int = 4, device="cpu") -> torch.Tensor:
    """
    Create random condition masks for training.

    During training, we randomly select which effectors are "given" as conditions.
    This teaches the model to handle any conditioning pattern.

    Distribution:
      - 40% fully unconditional (mask = all zeros)
      - 20% condition on feet only
      - 10% condition on hands only
      - 15% condition on one random effector
      - 15% condition on three effectors
    """
    masks = torch.zeros(batch_size, num_effectors, device=device)

    for i in range(batch_size):
        r = torch.rand(1).item()
        if r < 0.40:
            # Fully unconditional
            pass
        elif r < 0.60:
            # Condition on feet
            masks[i, 0] = 1.0  # left_foot
            masks[i, 1] = 1.0  # right_foot
        elif r < 0.70:
            # Condition on hands
            masks[i, 2] = 1.0  # left_hand
            masks[i, 3] = 1.0  # right_hand
        elif r < 0.85:
            # One random effector
            j = torch.randint(0, num_effectors, (1,)).item()
            masks[i, j] = 1.0
        else:
            # Three random effectors
            perm = torch.randperm(num_effectors)[:3]
            masks[i, perm] = 1.0

    return masks


class Trainer:
    """Training loop for the pose diffusion model."""

    def __init__(self, config: dict, data_path: str, output_dir: str):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Training config
        train_cfg = config.get("training", {})
        self.batch_size = train_cfg.get("batch_size", 256)
        self.lr = train_cfg.get("learning_rate", 1e-4)
        self.weight_decay = train_cfg.get("weight_decay", 1e-4)
        self.num_epochs = train_cfg.get("num_epochs", 1000)
        self.cfg_drop_prob = train_cfg.get("cfg_drop_prob", 0.1)
        self.grad_clip = train_cfg.get("grad_clip", 1.0)
        self.log_interval = train_cfg.get("log_interval", 100)
        self.save_interval = train_cfg.get("save_interval", 50)
        self.val_interval = train_cfg.get("val_interval", 10)
        self.warmup_steps = train_cfg.get("warmup_steps", 500)
        self.ema_decay = train_cfg.get("ema_decay", 0.9999)

        # Data
        print(f"Loading data from {data_path}...")
        full_dataset = RobotPoseDataset(data_path, fit_normalizer=True)
        self.normalizer = full_dataset.normalizer

        # Split into train/val (90/10)
        n_total = len(full_dataset)
        n_val = max(1, int(n_total * 0.1))
        n_train = n_total - n_val
        train_dataset, val_dataset = random_split(
            full_dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(42)
        )

        self.train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=0, pin_memory=True, drop_last=True,
        )
        self.val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=0, pin_memory=True,
        )

        print(f"Dataset: {n_train} train, {n_val} val samples")

        # Model
        self.model = PoseDiffusionModel(config).to(self.device)
        num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model parameters: {num_params:,}")

        # EMA model
        self.ema_model = PoseDiffusionModel(config).to(self.device)
        self.ema_model.load_state_dict(self.model.state_dict())
        self.ema_model.eval()

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
        )

        # LR Scheduler
        lr_sched = train_cfg.get("lr_scheduler", "cosine")
        if lr_sched == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.num_epochs * len(self.train_loader),
                eta_min=self.lr * 0.01,
            )
        else:
            self.scheduler = None

        # Logging
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.train_losses = []
        self.val_losses = []

    def update_ema(self):
        """Update EMA model parameters."""
        with torch.no_grad():
            for ema_param, param in zip(self.ema_model.parameters(), self.model.parameters()):
                ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1 - self.ema_decay)

    def warmup_lr(self):
        """Linear warmup for learning rate."""
        if self.global_step < self.warmup_steps:
            lr_scale = min(1.0, self.global_step / self.warmup_steps)
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr * lr_scale

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}", leave=False)
        for batch in pbar:
            poses = batch["poses"].to(self.device)
            contacts = batch["contacts"].to(self.device)
            B = poses.shape[0]

            # Create random condition masks
            mask = create_condition_masks(B, device=self.device)

            # Warmup LR
            self.warmup_lr()

            # Forward pass
            result = self.model.training_loss(
                x_0=poses,
                contacts=contacts,
                mask=mask,
                cfg_drop_prob=self.cfg_drop_prob,
            )
            loss = result["loss"]

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()

            # LR scheduler step
            if self.scheduler is not None and self.global_step >= self.warmup_steps:
                self.scheduler.step()

            # EMA update
            self.update_ema()

            # Logging
            epoch_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            if self.global_step % self.log_interval == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

        return epoch_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(self) -> float:
        """Compute validation loss."""
        self.ema_model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            poses = batch["poses"].to(self.device)
            contacts = batch["contacts"].to(self.device)
            B = poses.shape[0]

            mask = create_condition_masks(B, device=self.device)

            result = self.ema_model.training_loss(
                x_0=poses,
                contacts=contacts,
                mask=mask,
                cfg_drop_prob=0.0,  # No CFG dropping during validation
            )
            total_loss += result["loss"].item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        ckpt = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "ema_model_state_dict": self.ema_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "best_val_loss": self.best_val_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }

        # Save latest
        path = self.output_dir / "checkpoint_latest.pt"
        torch.save(ckpt, path)

        # Save periodic
        if epoch % self.save_interval == 0:
            path = self.output_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            torch.save(ckpt, path)

        # Save best
        if is_best:
            path = self.output_dir / "checkpoint_best.pt"
            torch.save(ckpt, path)

        # Save normalizer
        self.normalizer.save(str(self.output_dir / "normalizer.npz"))

    def train(self):
        """Full training loop."""
        print(f"\nStarting training for {self.num_epochs} epochs...")
        print(f"Output directory: {self.output_dir}")
        print(f"Batch size: {self.batch_size}, LR: {self.lr}")
        print(f"CFG drop prob: {self.cfg_drop_prob}")
        print()

        start_time = time.time()

        for epoch in range(1, self.num_epochs + 1):
            # Train
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)

            # Validate
            if epoch % self.val_interval == 0:
                val_loss = self.validate()
                self.val_losses.append(val_loss)

                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss

                elapsed = time.time() - start_time
                print(
                    f"Epoch {epoch:4d}/{self.num_epochs} | "
                    f"Train Loss: {train_loss:.6f} | "
                    f"Val Loss: {val_loss:.6f} | "
                    f"Best: {self.best_val_loss:.6f} | "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.2e} | "
                    f"Time: {elapsed:.0f}s"
                )

                self.save_checkpoint(epoch, is_best)
            else:
                if epoch % 10 == 0:
                    print(f"Epoch {epoch:4d}/{self.num_epochs} | Train Loss: {train_loss:.6f}")

        # Final save
        self.save_checkpoint(self.num_epochs)

        # Save training history
        history = {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
        }
        with open(self.output_dir / "training_history.json", "w") as f:
            json.dump(history, f, indent=2)

        print(f"\nTraining complete! Best val loss: {self.best_val_loss:.6f}")
        print(f"Checkpoints saved to: {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train Robot Pose Diffusion Model")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file path")
    parser.add_argument("--data", type=str, required=True, help="Training data file (.json or .npz)")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--epochs", type=int, default=None, help="Override num_epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning_rate")
    parser.add_argument("--architecture", type=str, default=None, choices=["transformer", "mlp"],
                        help="Override model architecture")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply CLI overrides
    if args.epochs is not None:
        config["training"]["num_epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr
    if args.architecture is not None:
        config["model"]["architecture"] = args.architecture

    # Save effective config
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    # Train
    trainer = Trainer(config, args.data, args.output_dir)
    trainer.train()


if __name__ == "__main__":
    main()
