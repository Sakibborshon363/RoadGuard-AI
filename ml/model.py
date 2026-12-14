"""Neural Network Architectures for Road Damage Classification.

Implements three topicwise Deep Learning models for 3-class road inspection
(Normal, Crack, Pothole):
1. RoadDamageCNN_ANN: Custom Convolutional Neural Network feature extractor
   coupled with a 3-layer Artificial Neural Network (ANN) dense classifier.
2. TransferCNN_ANN: Pretrained MobileNetV3-Small CNN backbone with a custom
   multi-layer ANN classification head for high accuracy on small datasets.
3. RoadDamageMLP_ANN: Pure Artificial Neural Network (Multi-Layer Perceptron)
   operating on flattened spatial + gradient features for baseline comparison.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from ml import CLASS_NAMES


class ANNClassifierHead(nn.Module):
    """Multi-layer Artificial Neural Network (MLP) classification head."""

    def __init__(self, in_features: int, num_classes: int = len(CLASS_NAMES), dropout: float = 0.3) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.7),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class RoadDamageCNN_ANN(nn.Module):
    """Hybrid CNN + ANN Deep Learning model trained end-to-end on 128x128 RGB patches."""

    def __init__(self, num_classes: int = len(CLASS_NAMES), dropout: float = 0.3) -> None:
        super().__init__()
        # CNN Feature Extraction Stage (4 convolutional blocks)
        self.cnn_features = nn.Sequential(
            # Block 1: 128x128 -> 64x64
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 64x64 -> 32x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 4: 16x16 -> 8x8 -> 2x2 adaptive
            nn.Conv2d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        flattened_dim = 192 * 2 * 2  # 768 features fed into the ANN head
        self.ann_head = ANNClassifierHead(flattened_dim, num_classes=num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn_features(x)
        flat = torch.flatten(features, 1)
        return self.ann_head(flat)


class TransferCNN_ANN(nn.Module):
    """MobileNetV3-Small CNN backbone + Multi-layer ANN classification head."""

    def __init__(
        self,
        num_classes: int = len(CLASS_NAMES),
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        self.cnn_features = backbone.features
        self.avgpool = backbone.avgpool
        self.ann_head = ANNClassifierHead(576, num_classes=num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn_features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.ann_head(x)


class RoadDamageMLP_ANN(nn.Module):
    """Pure Artificial Neural Network (MLP) baseline operating on downsampled image tensor."""

    def __init__(self, num_classes: int = len(CLASS_NAMES), dropout: float = 0.3) -> None:
        super().__init__()
        # Downsample 128x128 -> 32x32 RGB (3072 input neurons)
        self.pool = nn.AdaptiveAvgPool2d((32, 32))
        self.ann = nn.Sequential(
            nn.Linear(32 * 32 * 3, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.ann(x)


def build_model(arch: str = "cnn_ann", num_classes: int = len(CLASS_NAMES), pretrained: bool = True) -> nn.Module:
    """Factory function returning the requested neural network architecture."""
    key = arch.lower().strip()
    if key == "cnn_ann":
        return RoadDamageCNN_ANN(num_classes=num_classes)
    if key == "transfer_cnn_ann":
        return TransferCNN_ANN(num_classes=num_classes, pretrained=pretrained)
    if key == "mlp_ann":
        return RoadDamageMLP_ANN(num_classes=num_classes)
    raise ValueError(f"Unsupported architecture '{arch}'. Choose from: cnn_ann, transfer_cnn_ann, mlp_ann")
