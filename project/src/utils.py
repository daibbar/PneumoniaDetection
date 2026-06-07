"""
utils.py — Utility Functions for Pneumonia Detection Project
=============================================================
Provides helper functions used across the project:
  - Seed setting for reproducibility
  - Device auto-detection (CUDA / CPU)
  - Class weight computation for imbalanced datasets
  - Early stopping to prevent overfitting
"""

import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across all libraries.

    Args:
        seed: Integer seed value (default: 42).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups

    # Make CuDNN deterministic (may slightly reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"[INFO] Random seed set to {seed}")


def get_device() -> torch.device:
    """
    Auto-detect and return the best available device.

    Returns:
        torch.device: CUDA device if available, otherwise CPU.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[INFO] Using CPU")
    return device


def compute_class_weights(dataset) -> torch.Tensor:
    """
    Compute pos_weight for BCEWithLogitsLoss to handle class imbalance.

    For binary classification with BCEWithLogitsLoss, pos_weight scales
    the loss for the positive class (PNEUMONIA). If negatives outnumber
    positives, pos_weight > 1 to penalise missed positives more.

    Formula: pos_weight = num_negative / num_positive

    Args:
        dataset: A dataset (or ConcatDataset / Subset) with .targets attribute
                 or iterable (img, label) pairs.

    Returns:
        torch.Tensor: A scalar tensor with the positive class weight.
    """
    # Extract labels depending on dataset type
    if hasattr(dataset, "targets"):
        # Standard ImageFolder dataset
        labels = dataset.targets
    elif hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        # torch.utils.data.Subset — access parent dataset's targets
        labels = [dataset.dataset.targets[i] for i in dataset.indices]
    else:
        raise ValueError("Cannot extract labels from the provided dataset.")

    labels = np.array(labels)
    num_negative = int((labels == 0).sum())  # NORMAL
    num_positive = int((labels == 1).sum())  # PNEUMONIA

    # Avoid division by zero
    if num_positive == 0:
        raise ValueError("No positive (PNEUMONIA) samples found in dataset.")

    pos_weight = num_negative / num_positive
    print(f"[INFO] Class distribution — NORMAL: {num_negative}, PNEUMONIA: {num_positive}")
    print(f"[INFO] pos_weight = {pos_weight:.4f}")

    return torch.tensor([pos_weight], dtype=torch.float32)


class EarlyStopping:
    """
    Early stopping to halt training when validation loss stops improving.

    Monitors the validation loss and stops training if it hasn't improved
    by at least `min_delta` for `patience` consecutive epochs. Also saves
    the best model checkpoint.

    Usage:
        early_stopping = EarlyStopping(patience=5, path='best_model.pth')
        for epoch in range(num_epochs):
            train(...)
            val_loss = validate(...)
            early_stopping(val_loss, model)
            if early_stopping.early_stop:
                break
    """

    def __init__(self, patience: int = 5, min_delta: float = 0.001,
                 path: str = "best_model.pth", verbose: bool = True):
        """
        Args:
            patience:  Number of epochs to wait for improvement.
            min_delta: Minimum change in val loss to count as improvement.
            path:      File path to save the best model checkpoint.
            verbose:   If True, print messages on improvement / stopping.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.verbose = verbose

        # Internal state
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float, model: torch.nn.Module) -> None:
        """
        Check whether training should stop.

        Args:
            val_loss: Current epoch's validation loss.
            model:    The model to save if this is the best epoch so far.
        """
        if self.best_loss is None:
            # First epoch — save as baseline
            self.best_loss = val_loss
            self._save_checkpoint(val_loss, model)

        elif val_loss < self.best_loss - self.min_delta:
            # Improvement found — reset counter
            if self.verbose:
                print(f"  [EarlyStopping] Val loss improved "
                      f"({self.best_loss:.4f} → {val_loss:.4f}). Saving model.")
            self.best_loss = val_loss
            self._save_checkpoint(val_loss, model)
            self.counter = 0

        else:
            # No improvement — increment counter
            self.counter += 1
            if self.verbose:
                print(f"  [EarlyStopping] No improvement for "
                      f"{self.counter}/{self.patience} epochs.")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("  [EarlyStopping] Patience exhausted. Stopping training.")

    def _save_checkpoint(self, val_loss: float, model: torch.nn.Module) -> None:
        """Save model state dict to disk."""
        torch.save(model.state_dict(), self.path)
