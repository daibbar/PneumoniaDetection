"""
dataset.py — Data Loading and Preprocessing
=============================================
Handles all data-related operations:
  1. Load chest X-ray images using ImageFolder
  2. Merge the tiny validation set (16 images) into the training set
  3. Create a proper 80/20 stratified train/val split
  4. Apply data augmentation (training) and standard transforms (val/test)
  5. Build DataLoaders with proper batching and shuffling
"""

import os
from typing import Tuple, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

from src.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS, PIN_MEMORY,
    IMAGENET_MEAN, IMAGENET_STD,
    VAL_SPLIT, RANDOM_SEED, CLASS_NAMES
)


# ---------------------------------------------------------------------------
# Transform Pipelines
# ---------------------------------------------------------------------------

def get_train_transforms() -> transforms.Compose:
    """
    Training transforms with data augmentation.

    Pipeline:
      1. Resize to IMAGE_SIZE × IMAGE_SIZE
      2. Convert grayscale → RGB (some X-rays may be single-channel)
      3. Random horizontal flip (lungs are roughly symmetric)
      4. Random rotation up to ±10°
      5. Random affine translation (±5%)
      6. Convert to tensor
      7. Normalize with ImageNet statistics
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=3),  # Ensure 3 channels
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms() -> transforms.Compose:
    """
    Validation / Test transforms — no augmentation, just resize & normalize.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=3),  # Ensure 3 channels
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Dataset Construction
# ---------------------------------------------------------------------------

def create_datasets() -> Tuple[Subset, Subset, datasets.ImageFolder]:
    """
    Create train, validation, and test datasets.

    The original validation set is only 16 images (8 per class), which is
    too small for reliable validation. We merge it into the training set
    and then perform a stratified 80/20 split to create a proper
    validation set.

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    # ------------------------------------------------------------------
    # Step 1: Load original train and val sets with eval transforms
    #         (we apply train transforms later via a wrapper)
    # ------------------------------------------------------------------
    original_train = datasets.ImageFolder(root=TRAIN_DIR, transform=get_eval_transforms())
    original_val = datasets.ImageFolder(root=VAL_DIR, transform=get_eval_transforms())

    print(f"[INFO] Original training set size:   {len(original_train)}")
    print(f"[INFO] Original validation set size: {len(original_val)}")

    # ------------------------------------------------------------------
    # Step 2: Merge train + val into a single combined dataset
    # ------------------------------------------------------------------
    combined_dataset = ConcatDataset([original_train, original_val])
    total_size = len(combined_dataset)
    print(f"[INFO] Combined dataset size:        {total_size}")

    # Build a unified list of labels for stratification
    # ImageFolder stores labels in .targets; ConcatDataset doesn't,
    # so we concatenate them manually.
    combined_targets = original_train.targets + original_val.targets

    # ------------------------------------------------------------------
    # Step 3: Stratified 80/20 split
    # ------------------------------------------------------------------
    indices = list(range(total_size))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=VAL_SPLIT,
        random_state=RANDOM_SEED,
        stratify=combined_targets,
    )

    print(f"[INFO] New training set size:   {len(train_indices)}")
    print(f"[INFO] New validation set size: {len(val_indices)}")

    # ------------------------------------------------------------------
    # Step 4: Create Subset views into the combined dataset
    # ------------------------------------------------------------------
    # We need to apply different transforms to train vs val subsets.
    # Since Subset shares the parent's transform, we use a custom
    # wrapper dataset that overrides the transform.
    train_dataset = TransformSubset(combined_dataset, train_indices,
                                    transform=get_train_transforms())
    val_dataset = TransformSubset(combined_dataset, val_indices,
                                  transform=get_eval_transforms())

    # ------------------------------------------------------------------
    # Step 5: Load the test set separately
    # ------------------------------------------------------------------
    test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=get_eval_transforms())
    print(f"[INFO] Test set size:           {len(test_dataset)}")

    # Print class mapping
    print(f"[INFO] Class mapping: {original_train.class_to_idx}")

    return train_dataset, val_dataset, test_dataset


class TransformSubset(torch.utils.data.Dataset):
    """
    A Subset that re-applies a custom transform to raw images.

    Since the parent ConcatDataset already has eval transforms baked in,
    we need to load raw images and apply the desired transform ourselves.
    This wrapper accesses the underlying ImageFolder to get the raw file
    path, loads it, and applies the specified transform.

    Attributes:
        dataset:   The parent ConcatDataset.
        indices:   List of indices into the parent dataset.
        transform: The transform pipeline to apply.
        targets:   List of labels for this subset (used by compute_class_weights).
    """

    def __init__(self, dataset: ConcatDataset, indices: list,
                 transform: transforms.Compose):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

        # Pre-compute targets for easy access by utils.compute_class_weights
        self.targets = []
        for idx in indices:
            # ConcatDataset: figure out which sub-dataset and local index
            _, label = dataset[idx]
            self.targets.append(label)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        """
        Load an image from the underlying ImageFolder by file path,
        apply this subset's transform, and return (image, label).
        """
        # Map subset index → parent ConcatDataset index
        parent_idx = self.indices[idx]

        # Resolve which sub-dataset this index belongs to
        cumulative = 0
        for sub_dataset in self.dataset.datasets:
            if parent_idx < cumulative + len(sub_dataset):
                local_idx = parent_idx - cumulative
                # Get the raw file path and label from ImageFolder
                img_path, label = sub_dataset.samples[local_idx]
                break
            cumulative += len(sub_dataset)

        # Load the raw image using PIL (ImageFolder's default loader)
        from PIL import Image
        image = Image.open(img_path).convert("RGB")

        # Apply the designated transform
        if self.transform is not None:
            image = self.transform(image)

        return image, label


# ---------------------------------------------------------------------------
# DataLoader Construction
# ---------------------------------------------------------------------------

def create_dataloaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """
    Build DataLoaders for train, validation, and test sets.

    Args:
        batch_size:  Number of images per batch.
        num_workers: Number of parallel data loading workers.

    Returns:
        Tuple of (train_loader, val_loader, test_loader, dataset_sizes)
        where dataset_sizes is a dict with 'train', 'val', 'test' counts.
    """
    train_dataset, val_dataset, test_dataset = create_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,           # Shuffle training data each epoch
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,          # No shuffling for validation
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,          # No shuffling for testing
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
    )

    dataset_sizes = {
        "train": len(train_dataset),
        "val": len(val_dataset),
        "test": len(test_dataset),
    }

    print(f"\n[INFO] DataLoaders created:")
    print(f"  Train batches: {len(train_loader)} "
          f"({dataset_sizes['train']} images)")
    print(f"  Val batches:   {len(val_loader)} "
          f"({dataset_sizes['val']} images)")
    print(f"  Test batches:  {len(test_loader)} "
          f"({dataset_sizes['test']} images)")

    return train_loader, val_loader, test_loader, dataset_sizes


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """Quick smoke test — load one batch and print shapes."""
    from src.utils import set_seed
    set_seed(RANDOM_SEED)

    train_loader, val_loader, test_loader, sizes = create_dataloaders()

    # Grab one batch from the training loader
    images, labels = next(iter(train_loader))
    print(f"\nSample batch — images: {images.shape}, labels: {labels.shape}")
    print(f"Label values: {labels[:8].tolist()}")
