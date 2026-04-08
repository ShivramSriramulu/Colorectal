"""Model definitions for CRC-ICM-v1 baselines."""

import torch
import torch.nn as nn
from torchvision import models


def build_resnet50_classifier(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    Build ResNet50 with replaceable classifier head.
    Args:
        num_classes: number of output classes (7 for stain, 2 for region)
        pretrained: use ImageNet pretrained weights
    """
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
