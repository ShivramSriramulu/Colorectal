"""Multimodal fusion model: image encoder + metadata encoder + fusion block + heads."""

import torch
import torch.nn as nn
from torchvision import models


class FusionMultitaskResNet50(nn.Module):
    """
    Multimodal multi-task model:
    - Image branch: pretrained ResNet50 -> pooled embedding (2048)
    - Metadata branch: MLP 33 -> 64 -> 64
    - Fusion: concat -> MLP 256 -> stain head (7) + region head (2)
    """

    def __init__(
        self,
        meta_dim: int = 33,
        meta_hidden: int = 64,
        fusion_hidden: int = 256,
        num_stain_classes: int = 7,
        num_region_classes: int = 2,
        meta_dropout: float = 0.2,
        fusion_dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()
        # Image encoder
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.image_encoder = nn.Sequential(*list(backbone.children())[:-1])
        image_dim = 2048

        # Metadata encoder: 33 -> 64 -> 64
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, meta_hidden),
            nn.ReLU(),
            nn.Dropout(meta_dropout),
            nn.Linear(meta_hidden, meta_hidden),
            nn.ReLU(),
            nn.Dropout(meta_dropout),
        )
        meta_dim_out = meta_hidden

        # Fusion: concat(image, meta) -> 256
        fusion_in = image_dim + meta_dim_out
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(fusion_dropout),
        )

        # Heads
        self.stain_head = nn.Linear(fusion_hidden, num_stain_classes)
        self.region_head = nn.Linear(fusion_hidden, num_region_classes)

    def forward(
        self, images: torch.Tensor, metadata: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Image branch
        img_feat = self.image_encoder(images)
        img_feat = img_feat.flatten(1)  # (B, 2048)

        # Metadata branch
        meta_feat = self.meta_encoder(metadata)  # (B, 64)

        # Fusion
        fused = torch.cat([img_feat, meta_feat], dim=1)
        fused = self.fusion(fused)

        stain_logits = self.stain_head(fused)
        region_logits = self.region_head(fused)
        return stain_logits, region_logits


def build_fusion_multitask_resnet50(
    meta_dim: int = 33,
    num_stain_classes: int = 7,
    num_region_classes: int = 2,
    pretrained: bool = True,
) -> FusionMultitaskResNet50:
    """Build fusion multi-task ResNet50 model."""
    return FusionMultitaskResNet50(
        meta_dim=meta_dim,
        num_stain_classes=num_stain_classes,
        num_region_classes=num_region_classes,
        pretrained=pretrained,
    )
