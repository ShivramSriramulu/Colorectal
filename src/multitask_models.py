"""Multi-task model: shared ResNet50 backbone + stain and region heads."""

import torch
import torch.nn as nn
from torchvision import models


class ResNet50MultiTask(nn.Module):
    """
    Shared ResNet50 backbone with two heads:
    - stain head: 7 classes
    - region head: 2 classes (CT vs IM)
    """

    def __init__(
        self,
        num_stain_classes: int = 7,
        num_region_classes: int = 2,
        pretrained: bool = True,
    ):
        super().__init__()
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])  # remove fc
        in_features = 2048

        self.stain_head = nn.Linear(in_features, num_stain_classes)
        self.region_head = nn.Linear(in_features, num_region_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        features = features.flatten(1)
        stain_logits = self.stain_head(features)
        region_logits = self.region_head(features)
        return stain_logits, region_logits


def build_multitask_resnet50(
    num_stain_classes: int = 7,
    num_region_classes: int = 2,
    pretrained: bool = True,
) -> ResNet50MultiTask:
    """Build multi-task ResNet50 model."""
    return ResNet50MultiTask(
        num_stain_classes=num_stain_classes,
        num_region_classes=num_region_classes,
        pretrained=pretrained,
    )
