"""
evaluate.py — Model Evaluation on Test Set
============================================
Evaluates a trained model on the held-out test set and computes:
  - Accuracy, Precision, Recall, F1-score
  - AUC-ROC
  - Confusion matrix
  - Full classification report

Results are printed, saved to JSON, and visualised with plots.

Usage:
    python -m src.evaluate --model_path outputs/models/best_resnet18.pth --model_type resnet18
"""

import argparse
import json
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

from src.config import (
    MODEL_DIR, RESULTS_DIR, PLOT_DIR,
    BATCH_SIZE, RANDOM_SEED, CLASS_NAMES
)
from src.dataset import create_dataloaders
from src.models import get_model
from src.utils import set_seed, get_device


# ---------------------------------------------------------------------------
# Core Evaluation Functions
# ---------------------------------------------------------------------------

def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict:
    """
    Evaluate the model on the test set.

    Args:
        model:       Trained model (already loaded with best weights).
        test_loader: DataLoader for the test set.
        device:      Compute device.

    Returns:
        Dictionary containing all evaluation metrics and raw data:
            {
                'accuracy': float,
                'precision': float,
                'recall': float,
                'f1_score': float,
                'auc_roc': float,
                'confusion_matrix': [[tn, fp], [fn, tp]],
                'classification_report': str,
                'all_labels': list,
                'all_probs': list,
                'all_preds': list,
            }
    """
    model = model.to(device)
    model.eval()

    all_labels = []
    all_probs = []   # Sigmoid probabilities for AUC-ROC
    all_preds = []   # Binary predictions (threshold 0.5)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.float().to(device)

            # Forward pass
            outputs = model(images).squeeze(1)       # Raw logits
            probs = torch.sigmoid(outputs)             # Probabilities
            preds = (probs >= 0.5).long()              # Binary predictions

            all_labels.extend(labels.cpu().numpy().astype(int))
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # Convert to numpy arrays
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)

    # --- Compute Metrics ---
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc_roc = roc_auc_score(all_labels, all_probs)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Classification report
    report = classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    # ROC curve data
    fpr, tpr, _ = roc_curve(all_labels, all_probs)

    results = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "auc_roc": float(auc_roc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "all_labels": all_labels.tolist(),
        "all_probs": all_probs.tolist(),
        "all_preds": all_preds.tolist(),
    }

    return results


def print_results(results: Dict) -> None:
    """Pretty-print evaluation results to the console."""
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1-Score:  {results['f1_score']:.4f}")
    print(f"  AUC-ROC:   {results['auc_roc']:.4f}")
    print()
    print("Confusion Matrix:")
    cm = np.array(results["confusion_matrix"])
    print(f"  {'':>12} Pred NORMAL  Pred PNEUMONIA")
    print(f"  {'True NORMAL':>12}   {cm[0][0]:>6}       {cm[0][1]:>6}")
    print(f"  {'True PNEUM.':>12}   {cm[1][0]:>6}       {cm[1][1]:>6}")
    print()
    print("Classification Report:")
    print(results["classification_report"])
    print("=" * 60)


def save_results(results: Dict, save_path: str) -> None:
    """
    Save evaluation results to a JSON file.

    Note: We exclude large arrays (fpr, tpr, all_labels, all_probs,
    all_preds) from the JSON to keep it readable. Only scalar metrics
    and the confusion matrix are saved.
    """
    # Keep only the key metrics for the JSON file
    json_results = {
        "accuracy": results["accuracy"],
        "precision": results["precision"],
        "recall": results["recall"],
        "f1_score": results["f1_score"],
        "auc_roc": results["auc_roc"],
        "confusion_matrix": results["confusion_matrix"],
        "classification_report": results["classification_report"],
    }

    with open(save_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"[INFO] Results saved to {save_path}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    """Command-line interface for model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained pneumonia detection model on the test set."
    )
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="Path to the saved model checkpoint (.pth file)."
    )
    parser.add_argument(
        "--model_type", type=str, default="resnet18",
        choices=["simple_cnn", "resnet18"],
        help="Model architecture that was trained (default: resnet18)."
    )
    parser.add_argument(
        "--batch_size", type=int, default=BATCH_SIZE,
        help=f"Batch size for evaluation (default: {BATCH_SIZE})."
    )
    args = parser.parse_args()

    # --- Setup ---
    set_seed(RANDOM_SEED)
    device = get_device()

    # --- Data ---
    _, _, test_loader, _ = create_dataloaders(batch_size=args.batch_size)

    # --- Model ---
    model = get_model(args.model_type)
    model.load_state_dict(
        torch.load(args.model_path, map_location=device, weights_only=True)
    )
    print(f"[INFO] Loaded model weights from {args.model_path}")

    # --- Evaluate ---
    results = evaluate_model(model, test_loader, device)
    print_results(results)

    # --- Save Results ---
    results_path = os.path.join(RESULTS_DIR, f"eval_{args.model_type}.json")
    save_results(results, results_path)

    # --- Generate Plots ---
    from src.visualize import plot_confusion_matrix, plot_roc_curve

    cm = np.array(results["confusion_matrix"])
    plot_confusion_matrix(cm, os.path.join(PLOT_DIR, f"confusion_{args.model_type}.png"))

    plot_roc_curve(
        np.array(results["fpr"]),
        np.array(results["tpr"]),
        results["auc_roc"],
        os.path.join(PLOT_DIR, f"roc_{args.model_type}.png"),
    )

    print("\n[INFO] Evaluation complete!")


if __name__ == "__main__":
    main()
