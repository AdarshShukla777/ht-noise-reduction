#!/usr/bin/env python3
"""
src/train.py
────────────
Training entry point for fine-tuning HTDemucs on music noise removal.

Features
────────
• Reads ALL hyperparameters from config.yaml (no hardcoded magic numbers).
• Checkpoint system:  every improved model is saved to checkpoints/ as
      checkpoints/epoch_{N:04d}_valloss{val:.4f}.pth
  AND a symlink/copy is kept as checkpoints/best_model.pth.
• Resume support:  if a checkpoint path is passed (--resume), training
  continues from that epoch with the saved optimiser state.
• Data augmentation:  random volume scaling (starts after epoch N from config).
• Cosine-annealing LR schedule.

Usage
─────
    python src/train.py                          # fresh training from config.yaml
    python src/train.py --resume checkpoints/best_model.pth   # continue training
    python src/train.py --config my_config.yaml  # custom config
    python src/train.py --epochs 50              # override epoch count
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import yaml

# Project modules
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.dataset import create_dataloaders
from src.model   import create_2stem_demucs_model, build_loss


# ---------------------------------------------------------------------------
# LR scheduler factory
# ---------------------------------------------------------------------------

def build_scheduler(
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    warmup_ratio: float,
    warmup_start_factor: float,
    lr_min: float,
) -> Tuple[torch.optim.lr_scheduler._LRScheduler, int]:
    """
    Build a Linear-Warmup → Cosine-Annealing LR schedule.

    During the first ``warmup_epochs`` epochs the LR rises linearly from
    ``base_lr * warmup_start_factor`` to ``base_lr``.  After that, cosine
    annealing decays it down to ``lr_min`` over the remaining epochs.

    Parameters
    ----------
    optimizer           : the AdamW optimizer
    num_epochs          : total training epochs
    warmup_ratio        : fraction of epochs used for warmup (0.0 disables it)
    warmup_start_factor : fraction of base_lr to start warmup from (e.g. 0.01 = 1%)
    lr_min              : cosine annealing floor

    Returns
    -------
    scheduler     : SequentialLR (or CosineAnnealingLR if warmup disabled)
    warmup_epochs : number of warmup epochs (0 if warmup disabled)
    """
    warmup_epochs = max(1, round(num_epochs * warmup_ratio)) if warmup_ratio > 0 else 0
    cosine_epochs = num_epochs - warmup_epochs

    if warmup_epochs == 0:
        # No warmup — plain cosine schedule
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=lr_min
        )
        return scheduler, 0

    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(cosine_epochs, 1),
        eta_min=lr_min,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_epochs],
    )
    return scheduler, warmup_epochs


# ---------------------------------------------------------------------------
# Training loop helpers
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    augment_prob: float,
    augment_after_epoch: int,
    grad_clip: float,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    n_batches = len(loader)

    for batch_idx, (mixture, sources) in enumerate(loader):
        mixture = mixture.to(device, non_blocking=True)
        sources = sources.to(device, non_blocking=True)

        # Volume augmentation (random scaling) — only after warm-up epochs
        if epoch >= augment_after_epoch and torch.rand(1).item() < augment_prob:
            volume = 0.8 + 0.4 * torch.rand(1, device=device)
            mixture = mixture * volume
            sources = sources * volume

        optimizer.zero_grad()
        estimates = model(mixture)
        loss = criterion(estimates, sources)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 10 == 0 or batch_idx == n_batches - 1:
            print(
                f"  Epoch {epoch+1} | Batch {batch_idx+1}/{n_batches} | "
                f"Loss: {loss.item():.4f}",
                end="\r",
            )

    print()  # newline after \r progress
    return total_loss / n_batches


def validate_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run validation and return mean loss."""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for mixture, sources in loader:
            mixture = mixture.to(device, non_blocking=True)
            sources = sources.to(device, non_blocking=True)
            estimates = model(mixture)
            loss = criterion(estimates, sources)
            total_loss += loss.item()

    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# Checkpoint management
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    train_loss: float,
    val_loss: float,
    checkpoint_dir: str,
    is_best: bool,
) -> str:
    """
    Save a checkpoint to checkpoints/epoch_{N:04d}_val{loss:.4f}.pth.
    If is_best, also copy it to checkpoints/best_model.pth.

    Returns the path to the saved checkpoint.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    filename = f"epoch_{epoch:04d}_val{val_loss:.4f}.pth"
    ckpt_path = os.path.join(checkpoint_dir, filename)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
        },
        ckpt_path,
    )

    if is_best:
        best_path = os.path.join(checkpoint_dir, "best_model.pth")
        shutil.copy2(ckpt_path, best_path)
        print(f"  💾 Best model → {best_path}  (val loss: {val_loss:.4f})")

    return ckpt_path


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
) -> Tuple[int, float]:
    """
    Load a checkpoint and restore model/optimizer/scheduler state.

    Returns
    -------
    start_epoch   : epoch to resume from (saved_epoch + 1)
    best_val_loss : best validation loss seen so far
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"  ↩  Resuming from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    start_epoch   = ckpt.get("epoch", 0) + 1
    best_val_loss = ckpt.get("val_loss", float("inf"))

    print(f"  ↩  Resuming at epoch {start_epoch} | best val loss so far: {best_val_loss:.4f}")
    return start_epoch, best_val_loss


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_demucs(
    model: nn.Module,
    train_loader,
    val_loader,
    cfg: dict,
    device: torch.device,
    resume_checkpoint: str = None,
) -> Tuple[List[float], List[float]]:
    """
    Full training loop for HTDemucs fine-tuning.

    Parameters
    ----------
    model             : HTDemucs model (already moved to device)
    train_loader      : training DataLoader
    val_loader        : validation DataLoader
    cfg               : full config dict (from config.yaml)
    device            : torch.device
    resume_checkpoint : path to .pth file to resume from (optional)

    Returns
    -------
    train_losses, val_losses : per-epoch loss lists
    """
    tcfg = cfg["training"]

    criterion = build_loss(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
    )
    num_epochs          = tcfg["epochs"]
    warmup_ratio        = tcfg.get("warmup_ratio", 0.10)
    warmup_start_factor = tcfg.get("warmup_start_factor", 0.01)

    scheduler, warmup_epochs = build_scheduler(
        optimizer,
        num_epochs=num_epochs,
        warmup_ratio=warmup_ratio,
        warmup_start_factor=warmup_start_factor,
        lr_min=tcfg["lr_min"],
    )

    checkpoint_dir    = tcfg["checkpoint_dir"]
    grad_clip         = tcfg["grad_clip"]
    augment_prob      = tcfg["augment_prob"]
    augment_after     = tcfg["augment_after_epoch"]

    train_losses: List[float] = []
    val_losses:   List[float] = []
    best_val_loss = float("inf")
    start_epoch   = 0

    # ---- resume ----
    if resume_checkpoint:
        start_epoch, best_val_loss = load_checkpoint(
            resume_checkpoint, model, optimizer, scheduler, device
        )
    else:
        print("  🆕 Starting fresh training (no checkpoint given)")

    print(f"\n{'='*60}")
    print(f"  Training : epochs {start_epoch+1}–{num_epochs}")
    print(f"  Device   : {device}")
    print(f"  Batch    : {tcfg['batch_size']}")
    if warmup_epochs > 0:
        print(f"  LR       : {tcfg['learning_rate']}")
        print(f"  Warmup   : epochs 1–{warmup_epochs} "
              f"({warmup_ratio*100:.0f}%)  "
              f"{tcfg['learning_rate']*warmup_start_factor:.2e} → {tcfg['learning_rate']:.2e}")
        print(f"  Cosine   : epochs {warmup_epochs+1}–{num_epochs}  "
              f"{tcfg['learning_rate']:.2e} → {tcfg['lr_min']:.2e}")
    else:
        print(f"  LR       : {tcfg['learning_rate']}  →  {tcfg['lr_min']} (cosine, no warmup)")
    print(f"  Chkpts   : {checkpoint_dir}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, num_epochs):
        t0 = time.time()

        # Show which LR phase we are in
        phase_tag = (
            f"🔥 Warmup  ({epoch+1}/{warmup_epochs})"
            if warmup_epochs > 0 and epoch < warmup_epochs
            else "📉 Cosine"
        )
        print(f"Epoch {epoch+1}/{num_epochs}  [{phase_tag}]  " + "─" * 30)

        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            epoch, augment_prob, augment_after, grad_clip,
        )
        val_loss = validate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]
        print(
            f"  Train: {train_loss:.4f}  |  Val: {val_loss:.4f}  |  "
            f"LR: {current_lr:.2e}  |  {elapsed:.1f}s"
        )

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        save_checkpoint(
            model, optimizer, scheduler,
            epoch, train_loss, val_loss,
            checkpoint_dir, is_best,
        )

    print(f"\n✅ Training complete!  Best val loss: {best_val_loss:.4f}")
    print(f"   Best model saved at: {os.path.join(checkpoint_dir, 'best_model.pth')}")
    return train_losses, val_losses


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune HTDemucs for music noise removal.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml.",
    )
    parser.add_argument(
        "--resume", default=None, metavar="CHECKPOINT",
        help="Path to a .pth checkpoint to resume training from.",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override the number of epochs from config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Data ---
    print("\n📂 Loading datasets …")
    train_loader, val_loader = create_dataloaders(args.config)
    print(f"  Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    # --- Model ---
    print("\n🏗  Building model …")
    model = create_2stem_demucs_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")

    # --- Train ---
    train_losses, val_losses = train_demucs(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
        resume_checkpoint=args.resume,
    )


if __name__ == "__main__":
    main()
