"""
visualize.py — Visualization Functions
========================================
All plotting functions for the pneumonia detection project:
  - Training history curves (loss & accuracy)
  - Confusion matrix heatmap
  - ROC curve
  - Sample predictions grid
  - Class distribution bar chart

All functions save plots to disk and optionally display them.
Uses matplotlib with a clean, professional style.
"""

import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (no display needed)

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, PLOT_DIR


# Set a clean plotting style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("deep")


# ---------------------------------------------------------------------------
# 1. Training History
# ---------------------------------------------------------------------------

def plot_training_history(
    history: Dict[str, List[float]],
    save_path: str = None,
) -> None:
    """
    Plot training and validation loss & accuracy curves.

    Creates a figure with 2 subplots:
      - Left:  Loss curves (train vs. validation)
      - Right: Accuracy curves (train vs. validation)

    Args:
        history:   Dictionary with keys 'train_loss', 'val_loss',
                   'train_acc', 'val_acc' (and optionally 'train_f1', 'val_f1').
        save_path: File path to save the figure. If None, saves to PLOT_DIR.
    """
    if save_path is None:
        save_path = os.path.join(PLOT_DIR, "training_history.png")

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Loss Curves ---
    ax1.plot(epochs, history["train_loss"], "b-o", markersize=3,
             label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r-o", markersize=3,
             label="Val Loss", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # --- Accuracy Curves ---
    ax2.plot(epochs, history["train_acc"], "b-o", markersize=3,
             label="Train Accuracy", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "r-o", markersize=3,
             label="Val Accuracy", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("Training & Validation Accuracy", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Training history plot saved to {save_path}")


# ---------------------------------------------------------------------------
# 2. Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: str = None,
) -> None:
    """
    Plot a confusion matrix as a seaborn heatmap.

    Args:
        cm:        2×2 confusion matrix (from sklearn.metrics.confusion_matrix).
        save_path: File path to save the figure.
    """
    if save_path is None:
        save_path = os.path.join(PLOT_DIR, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,             # Show numbers in each cell
        fmt="d",                # Integer format
        cmap="Blues",            # Blue colour map
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        square=True,
        linewidths=1,
        linecolor="white",
        annot_kws={"size": 16, "fontweight": "bold"},
        ax=ax,
    )

    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold")
    ax.tick_params(labelsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Confusion matrix plot saved to {save_path}")


# ---------------------------------------------------------------------------
# 3. ROC Curve
# ---------------------------------------------------------------------------

def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    save_path: str = None,
) -> None:
    """
    Plot the Receiver Operating Characteristic (ROC) curve.

    Args:
        fpr:       False positive rates.
        tpr:       True positive rates.
        auc:       Area under the ROC curve.
        save_path: File path to save the figure.
    """
    if save_path is None:
        save_path = os.path.join(PLOT_DIR, "roc_curve.png")

    fig, ax = plt.subplots(figsize=(7, 6))

    # Plot ROC curve
    ax.plot(fpr, tpr, color="#2196F3", linewidth=2.5,
            label=f"ROC Curve (AUC = {auc:.4f})")

    # Plot diagonal (random classifier baseline)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--",
            linewidth=1.5, label="Random Classifier")

    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curve", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] ROC curve plot saved to {save_path}")


# ---------------------------------------------------------------------------
# 4. Sample Predictions
# ---------------------------------------------------------------------------

def plot_sample_predictions(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    save_path: str = None,
    n: int = 8,
) -> None:
    """
    Display a grid of sample images with true and predicted labels.

    Shows n images from the dataloader with colour-coded titles:
      - Green: correct prediction
      - Red:   incorrect prediction

    Args:
        model:      Trained model.
        dataloader: DataLoader to sample images from.
        device:     Compute device.
        save_path:  File path to save the figure.
        n:          Number of sample images to display (default: 8).
    """
    if save_path is None:
        save_path = os.path.join(PLOT_DIR, "sample_predictions.png")

    model = model.to(device)
    model.eval()

    # Grab one batch of images
    images, labels = next(iter(dataloader))
    images = images[:n]
    labels = labels[:n]

    # Get predictions
    with torch.no_grad():
        outputs = model(images.to(device)).squeeze(1)
        probs = torch.sigmoid(outputs).cpu().numpy()
        preds = (probs >= 0.5).astype(int)
    labels_np = labels.numpy()

    # De-normalise images for display
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)

    # Determine grid layout
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten() if n > 1 else [axes]

    for i in range(n):
        ax = axes[i]
        # Convert tensor (C, H, W) → numpy (H, W, C) and de-normalise
        img = images[i].numpy().transpose(1, 2, 0)
        img = img * std + mean
        img = np.clip(img, 0, 1)

        ax.imshow(img)
        ax.axis("off")

        true_label = CLASS_NAMES[labels_np[i]]
        pred_label = CLASS_NAMES[preds[i]]
        prob = probs[i]

        # Colour code: green if correct, red if wrong
        colour = "green" if labels_np[i] == preds[i] else "red"
        ax.set_title(
            f"True: {true_label}\nPred: {pred_label} ({prob:.2f})",
            fontsize=10, color=colour, fontweight="bold",
        )

    # Hide any unused subplot axes
    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Sample Predictions", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Sample predictions plot saved to {save_path}")


# ---------------------------------------------------------------------------
# 5. Class Distribution
# ---------------------------------------------------------------------------

def plot_class_distribution(
    dataset_sizes: Dict[str, int],
    save_path: str = None,
) -> None:
    """
    Plot a bar chart of dataset split sizes.

    Args:
        dataset_sizes: Dict with keys 'train', 'val', 'test' and integer counts.
        save_path:     File path to save the figure.
    """
    if save_path is None:
        save_path = os.path.join(PLOT_DIR, "class_distribution.png")

    splits = list(dataset_sizes.keys())
    counts = list(dataset_sizes.values())
    colours = ["#4CAF50", "#FFC107", "#2196F3"]  # Green, Amber, Blue

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(splits, counts, color=colours[:len(splits)],
                  edgecolor="white", linewidth=1.5, width=0.5)

    # Add count labels on top of each bar
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            f"{count:,}",
            ha="center", va="bottom", fontsize=13, fontweight="bold",
        )

    ax.set_xlabel("Dataset Split", fontsize=13)
    ax.set_ylabel("Number of Images", fontsize=13)
    ax.set_title("Dataset Distribution", fontsize=15, fontweight="bold")
    ax.tick_params(labelsize=12)
    ax.set_ylim([0, max(counts) * 1.15])
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Class distribution plot saved to {save_path}")


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """Quick test — generate a sample class distribution plot."""
    sample_sizes = {"train": 4186, "val": 1046, "test": 624}
    plot_class_distribution(sample_sizes)
    print("[INFO] Test plot generated successfully.")
