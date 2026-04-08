"""Image transforms using Albumentations."""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np

from .config import IMG_SIZE, IMG_MEAN, IMG_STD


def get_train_transforms() -> A.Compose:
    """Moderate augmentation for training."""
    return A.Compose([
        A.Resize(IMG_SIZE[0], IMG_SIZE[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.3),
        A.Normalize(mean=IMG_MEAN, std=IMG_STD),
        ToTensorV2(),
    ])


def get_eval_transforms() -> A.Compose:
    """No augmentation for eval/val/test."""
    return A.Compose([
        A.Resize(IMG_SIZE[0], IMG_SIZE[1]),
        A.Normalize(mean=IMG_MEAN, std=IMG_STD),
        ToTensorV2(),
    ])


def apply_transform(transform, image: np.ndarray) -> "torch.Tensor":
    """Apply transform to image. Returns tensor (C, H, W)."""
    result = transform(image=image)
    return result["image"]
