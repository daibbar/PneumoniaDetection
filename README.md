# Pneumonia Detection from Chest X-Rays

A deep learning project that classifies chest X-ray images as **NORMAL** or **PNEUMONIA** using PyTorch. Built as an educational project demonstrating core deep learning fundamentals including CNNs, transfer learning, and proper training practices.

## Overview

This project implements two neural network architectures:

1. **SimpleCNN** — A custom 3-block convolutional neural network built from scratch
2. **ResNet18Transfer** — Transfer learning with a pre-trained ResNet18 backbone

Key techniques used:
- **Data augmentation** (flip, rotation, translation) to improve generalisation
- **Class-weighted loss** (BCEWithLogitsLoss with `pos_weight`) to handle the ~74% PNEUMONIA class imbalance
- **Early stopping** to prevent overfitting
- **Learning rate scheduling** (ReduceLROnPlateau)
- **Stratified splitting** to merge the tiny validation set and create a proper 80/20 split

## Dataset

The [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset:

| Split     | NORMAL | PNEUMONIA | Total |
|-----------|--------|-----------|-------|
| Train     | 1,341  | 3,875     | 5,216 |
| Val (raw) | 8      | 8         | 16    |
| Test      | 234    | 390       | 624   |

> **Note:** The original validation set (16 images) is too small for reliable validation. We merge it into the training set and perform a stratified 80/20 split.

## Project Structure

```
ML/
├── dataSet/
│   └── chest_xray/
│       ├── train/           # Training images
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       ├── val/             # Original validation (16 images)
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       └── test/            # Test images
│           ├── NORMAL/
│           └── PNEUMONIA/
├── src/
│   ├── __init__.py          # Package initialiser
│   ├── config.py            # Central configuration
│   ├── dataset.py           # Data loading and preprocessing
│   ├── models.py            # Model architectures
│   ├── train.py             # Training pipeline
│   ├── evaluate.py          # Model evaluation
│   ├── visualize.py         # Plotting functions
│   └── utils.py             # Utility functions
├── outputs/
│   ├── models/              # Saved model checkpoints
│   ├── plots/               # Generated visualisations
│   └── results/             # Evaluation results (JSON)
├── requirements.txt
└── README.md
```

## Setup

### 1. Clone and navigate to the project

```bash
cd /path/to/ML
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify the dataset

Ensure `dataSet/chest_xray/` exists with the directory structure shown above.

## Training

### Train with ResNet18 (recommended)

```bash
python -m src.train --model resnet18 --epochs 25 --batch_size 32 --lr 1e-4
```

### Train with SimpleCNN

```bash
python -m src.train --model simple_cnn --epochs 25 --batch_size 32 --lr 1e-4
```

### CLI Arguments

| Argument       | Default     | Description                    |
|----------------|-------------|--------------------------------|
| `--model`      | `resnet18`  | `simple_cnn` or `resnet18`     |
| `--epochs`     | `25`        | Number of training epochs      |
| `--batch_size` | `32`        | Batch size                     |
| `--lr`         | `1e-4`      | Learning rate                  |

The best model checkpoint is saved to `outputs/models/`.

## Evaluation

Evaluate a trained model on the test set:

```bash
python -m src.evaluate --model_path outputs/models/best_resnet18.pth --model_type resnet18
```

This will:
- Print accuracy, precision, recall, F1-score, and AUC-ROC
- Generate a confusion matrix plot
- Generate an ROC curve plot
- Save results to `outputs/results/`

## Results

*Results will be populated after training.*

| Metric    | SimpleCNN | ResNet18 |
|-----------|-----------|----------|
| Accuracy  | —         | —        |
| Precision | —         | —        |
| Recall    | —         | —        |
| F1-Score  | —         | —        |
| AUC-ROC   | —         | —        |

## Technical Details

- **Loss function:** BCEWithLogitsLoss with `pos_weight` to address class imbalance
- **Optimizer:** Adam with learning rate 1e-4
- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=3)
- **Early stopping:** Patience of 5 epochs
- **Image preprocessing:** Resize to 224×224, convert to RGB, normalise with ImageNet statistics
- **Augmentation (training only):** Random horizontal flip, rotation (±10°), affine translation (±5%)
- **Reproducibility:** All random seeds set to 42

## License

This project is for educational purposes.
