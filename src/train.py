"""
train.py — Model Training Pipeline
=====================================
Handles the complete training loop:
  - Training and validation passes each epoch
  - Loss computation with class-weighted BCEWithLogitsLoss
  - Metric tracking (loss, accuracy, F1-score)
  - Learning rate scheduling (ReduceLROnPlateau)
  - Early stopping with best model checkpointing
  - Training history for later visualization

Can be used as:
  - Imported module:  from src.train import train_model
  - CLI script:       python -m src.train --model resnet18 --epochs 25
"""

import argparse
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.config import (
    NUM_EPOCHS, LEARNING_RATE, BATCH_SIZE,
    MODEL_DIR, EARLY_STOP_PATIENCE, MIN_DELTA, RANDOM_SEED
)
from src.dataset import create_dataloaders
from src.models import get_model
from src.utils import set_seed, get_device, compute_class_weights, EarlyStopping


# ---------------------------------------------------------------------------
# Core Training Function
# ---------------------------------------------------------------------------

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    num_epochs: int = NUM_EPOCHS,
    patience: int = EARLY_STOP_PATIENCE,
    save_path: str = None,
) -> Dict[str, List[float]]:
    """
    Train the model and return the training history.

    Args:
        model:        The neural network to train.
        train_loader: DataLoader for training data.
        val_loader:   DataLoader for validation data.
        criterion:    Loss function (BCEWithLogitsLoss with pos_weight).
        optimizer:    Optimizer (Adam).
        scheduler:    Learning rate scheduler (ReduceLROnPlateau).
        device:       Device to train on (cuda / cpu).
        num_epochs:   Maximum number of training epochs.
        patience:     Early stopping patience.
        save_path:    Path to save the best model checkpoint.

    Returns:
        Dictionary with training history:
            {
                'train_loss': [...], 'val_loss': [...],
                'train_acc': [...],  'val_acc': [...],
                'train_f1': [...],   'val_f1': [...]
            }
    """
    # Default save path
    if save_path is None:
        save_path = os.path.join(MODEL_DIR, "best_model.pth")

    # Move model to device
    model = model.to(device)

    # Initialise early stopping
    early_stopping = EarlyStopping(
        patience=patience,
        min_delta=MIN_DELTA,
        path=save_path,
        verbose=True,
    )

    # Training history
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [],  "val_acc": [],
        "train_f1": [],   "val_f1": [],
    }

    print(f"\n{'='*60}")
    print(f"Starting training for {num_epochs} epochs")
    print(f"Device: {device} | Optimizer: Adam | LR: {optimizer.defaults['lr']}")
    print(f"{'='*60}\n")

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()

        # --- Training Phase ---
        train_loss, train_acc, train_f1 = _run_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer, is_training=True,
        )

        # --- Validation Phase ---
        val_loss, val_acc, val_f1 = _run_epoch(
            model, val_loader, criterion, device,
            optimizer=None, is_training=False,
        )

        # --- Learning Rate Scheduling ---
        # ReduceLROnPlateau monitors val_loss
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # --- Record History ---
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_f1"].append(train_f1)
        history["val_f1"].append(val_f1)

        # --- Print Epoch Summary ---
        elapsed = time.time() - epoch_start
        print(
            f"Epoch [{epoch:02d}/{num_epochs}] — {elapsed:.1f}s | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # --- Early Stopping Check ---
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print(f"\n[INFO] Early stopping triggered at epoch {epoch}.")
            break

    # Load the best model weights
    print(f"\n[INFO] Loading best model from {save_path}")
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))

    return history


# ---------------------------------------------------------------------------
# Single Epoch (Train or Validate)
# ---------------------------------------------------------------------------

def _run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer=None,
    is_training: bool = True,
) -> Tuple[float, float, float]:
    """
    Run one epoch of training or validation.

    Args:
        model:       The neural network.
        dataloader:  DataLoader for this phase.
        criterion:   Loss function.
        device:      Compute device.
        optimizer:   Optimizer (None for validation).
        is_training: If True, update model weights.

    Returns:
        Tuple of (average_loss, accuracy, f1_score).
    """
    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    all_labels = []
    all_preds = []

    # Context manager: no gradients needed during validation
    context = torch.enable_grad() if is_training else torch.no_grad()

    with context:
        for images, labels in dataloader:
            # Move data to device
            images = images.to(device)
            labels = labels.float().to(device)  # BCEWithLogitsLoss needs float

            # Forward pass
            outputs = model(images).squeeze(1)  # (batch,) logits
            loss = criterion(outputs, labels)

            if is_training:
                # Backward pass and optimisation
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Accumulate metrics
            running_loss += loss.item() * images.size(0)

            # Convert logits → predictions (threshold at 0.5 probability)
            preds = (torch.sigmoid(outputs) >= 0.5).long()
            all_labels.extend(labels.cpu().numpy().astype(int))
            all_preds.extend(preds.cpu().numpy())

    # Compute epoch-level metrics
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = np.mean(np.array(all_labels) == np.array(all_preds))
    epoch_f1 = f1_score(all_labels, all_preds, zero_division=0)

    return epoch_loss, epoch_acc, epoch_f1


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    """Command-line interface for training."""
    parser = argparse.ArgumentParser(
        description="Train a pneumonia detection model on chest X-rays."
    )
    parser.add_argument(
        "--model", type=str, default="resnet18",
        choices=["simple_cnn", "resnet18"],
        help="Model architecture to train (default: resnet18)."
    )
    parser.add_argument(
        "--epochs", type=int, default=NUM_EPOCHS,
        help=f"Number of training epochs (default: {NUM_EPOCHS})."
    )
    parser.add_argument(
        "--batch_size", type=int, default=BATCH_SIZE,
        help=f"Batch size (default: {BATCH_SIZE})."
    )
    parser.add_argument(
        "--lr", type=float, default=LEARNING_RATE,
        help=f"Learning rate (default: {LEARNING_RATE})."
    )
    args = parser.parse_args()

    # --- Setup ---
    set_seed(RANDOM_SEED)
    device = get_device()

    # --- Data ---
    train_loader, val_loader, _, dataset_sizes = create_dataloaders(
        batch_size=args.batch_size
    )

    # --- Model ---
    model = get_model(args.model)

    # --- Class Weights ---
    pos_weight = compute_class_weights(train_loader.dataset)
    pos_weight = pos_weight.to(device)

    # --- Loss, Optimizer, Scheduler ---
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # --- Train ---
    save_path = os.path.join(MODEL_DIR, f"best_{args.model}.pth")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=args.epochs,
        save_path=save_path,
    )

    # --- Save Training History ---
    import json
    history_path = os.path.join(MODEL_DIR, f"history_{args.model}.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[INFO] Training history saved to {history_path}")

    # --- Plot Training Curves ---
    from src.visualize import plot_training_history
    from src.config import PLOT_DIR
    plot_training_history(history, os.path.join(PLOT_DIR, f"training_{args.model}.png"))

    print("\n[INFO] Training complete!")


if __name__ == "__main__":
    main()
