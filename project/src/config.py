"""
config.py — Central Configuration for Pneumonia Detection Project
=================================================================
All paths, hyperparameters, and constants are defined here so that
every other module imports from a single source of truth.
"""

import os

# ---------------------------------------------------------------------------
# Project root is one level above the `src/` directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Dataset Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(PROJECT_ROOT, "dataSet", "chest_xray")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")

# ---------------------------------------------------------------------------
# Output Directories — created automatically when needed
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")

# Create output directories if they don't exist
for _dir in [OUTPUT_DIR, MODEL_DIR, PLOT_DIR, RESULTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Image Settings
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224          # Input image size (224×224 for ResNet compatibility)
NUM_CHANNELS = 3          # RGB images

# ---------------------------------------------------------------------------
# Training Hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 25
EARLY_STOP_PATIENCE = 5   # Stop if val loss doesn't improve for 5 epochs
MIN_DELTA = 0.001          # Minimum improvement to count as progress

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
NUM_WORKERS = 2            # Parallel data loading workers
PIN_MEMORY = True          # Speed-up for CUDA transfers

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Dataset Split
# ---------------------------------------------------------------------------
VAL_SPLIT = 0.2            # 80% train / 20% validation (after merging tiny val)

# ---------------------------------------------------------------------------
# Class Names
# ---------------------------------------------------------------------------
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
NUM_CLASSES = 1            # Binary classification (single sigmoid output)

# ---------------------------------------------------------------------------
# ImageNet Normalization Stats (used for transfer learning)
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
