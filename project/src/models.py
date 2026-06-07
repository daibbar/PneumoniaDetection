"""
models.py — Neural Network Architectures
==========================================
Two models for pneumonia detection from chest X-rays:

1. SimpleCNN      — A custom 3-block CNN built from scratch
2. ResNet18Transfer — Transfer learning with a pre-trained ResNet18

Both output a single logit (binary classification with BCEWithLogitsLoss).
"""

import torch
import torch.nn as nn
from torchvision import models


# ---------------------------------------------------------------------------
# Model 1: Simple CNN (from scratch)
# ---------------------------------------------------------------------------

class SimpleCNN(nn.Module):
    """
    A straightforward 3-block convolutional neural network.

    Architecture:
        Block 1: Conv(3→32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
        Block 2: Conv(32→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
        Block 3: Conv(64→128, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
        Global:  AdaptiveAvgPool(1×1)
        FC:      128 → 64 → 1  (with Dropout)

    The model uses:
        - Batch normalization to stabilise training
        - Dropout (0.5) to prevent overfitting
        - Adaptive average pooling so input size doesn't need to be fixed
    """

    def __init__(self):
        super(SimpleCNN, self).__init__()

        # --- Convolutional Blocks ---
        # Each block: Conv2d → BatchNorm2d → ReLU → MaxPool2d

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32,
                      kernel_size=3, padding=1),    # 224×224 → 224×224
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 224×224 → 112×112
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64,
                      kernel_size=3, padding=1),    # 112×112 → 112×112
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 112×112 → 56×56
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128,
                      kernel_size=3, padding=1),    # 56×56 → 56×56
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 56×56 → 28×28
        )

        # --- Global Average Pooling ---
        # Reduces each feature map to a single value (128-dim vector)
        self.global_pool = nn.AdaptiveAvgPool2d(output_size=1)

        # --- Fully Connected Classifier ---
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(64, 1),       # Single logit for binary classification
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, 3, H, W).

        Returns:
            Raw logit of shape (batch, 1). Apply sigmoid for probability.
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_pool(x)            # (batch, 128, 1, 1)
        x = x.view(x.size(0), -1)          # (batch, 128)
        x = self.classifier(x)             # (batch, 1)
        return x


# ---------------------------------------------------------------------------
# Model 2: ResNet18 Transfer Learning
# ---------------------------------------------------------------------------

class ResNet18Transfer(nn.Module):
    """
    ResNet18 pre-trained on ImageNet, fine-tuned for pneumonia detection.

    Strategy:
        - Load ResNet18 with ImageNet weights
        - Replace the final fully-connected layer (512 → 1)
        - Optionally freeze early layers to train only the classifier

    This leverages features learned from millions of natural images,
    which transfer surprisingly well to medical imaging tasks.
    """

    def __init__(self, pretrained: bool = True):
        """
        Args:
            pretrained: If True, load ImageNet pre-trained weights.
        """
        super(ResNet18Transfer, self).__init__()

        # Load the pre-trained ResNet18
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            self.model = models.resnet18(weights=weights)
            print("[INFO] Loaded ResNet18 with ImageNet pre-trained weights.")
        else:
            self.model = models.resnet18(weights=None)
            print("[INFO] Loaded ResNet18 without pre-trained weights.")

        # Replace the final fully-connected layer
        # Original: Linear(512, 1000) for ImageNet's 1000 classes
        # New:      Linear(512, 1)    for binary classification
        num_features = self.model.fc.in_features  # 512
        self.model.fc = nn.Linear(num_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through ResNet18.

        Args:
            x: Input tensor of shape (batch, 3, 224, 224).

        Returns:
            Raw logit of shape (batch, 1).
        """
        return self.model(x)

    def freeze_backbone(self) -> None:
        """
        Freeze all layers except the final fully-connected layer.
        Useful for initial training — only the classifier is updated.
        """
        for param in self.model.parameters():
            param.requires_grad = False
        # Unfreeze the FC layer
        for param in self.model.fc.parameters():
            param.requires_grad = True
        print("[INFO] Backbone frozen. Only FC layer will be trained.")

    def unfreeze_backbone(self) -> None:
        """
        Unfreeze all layers for full fine-tuning.
        Typically done after the classifier has been warmed up.
        """
        for param in self.model.parameters():
            param.requires_grad = True
        print("[INFO] All layers unfrozen for fine-tuning.")


# ---------------------------------------------------------------------------
# Model Factory
# ---------------------------------------------------------------------------

def get_model(model_name: str = "resnet18") -> nn.Module:
    """
    Factory function to create a model by name.

    Args:
        model_name: One of 'simple_cnn' or 'resnet18'.

    Returns:
        An nn.Module instance.
    """
    model_name = model_name.lower().strip()

    if model_name == "simple_cnn":
        print("[INFO] Creating SimpleCNN model.")
        return SimpleCNN()
    elif model_name == "resnet18":
        print("[INFO] Creating ResNet18Transfer model.")
        return ResNet18Transfer(pretrained=True)
    else:
        raise ValueError(
            f"Unknown model: '{model_name}'. Choose 'simple_cnn' or 'resnet18'."
        )


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """Quick test — create each model and do a forward pass with dummy data."""
    # Dummy input: batch of 4 RGB images, 224×224
    dummy_input = torch.randn(4, 3, 224, 224)

    print("=" * 60)
    print("Testing SimpleCNN")
    print("=" * 60)
    cnn = SimpleCNN()
    output = cnn(dummy_input)
    print(f"  Input:  {dummy_input.shape}")
    print(f"  Output: {output.shape}")
    total_params = sum(p.numel() for p in cnn.parameters())
    print(f"  Total parameters: {total_params:,}")

    print()
    print("=" * 60)
    print("Testing ResNet18Transfer")
    print("=" * 60)
    resnet = ResNet18Transfer(pretrained=False)  # Skip download for test
    output = resnet(dummy_input)
    print(f"  Input:  {dummy_input.shape}")
    print(f"  Output: {output.shape}")
    total_params = sum(p.numel() for p in resnet.parameters())
    print(f"  Total parameters: {total_params:,}")
