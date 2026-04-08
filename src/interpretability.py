"""Interpretability utilities: Grad-CAM for ResNet50 stain classifier."""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import models


class GradCAM:
    """Grad-CAM for ResNet50. Hooks layer4 for activation and gradient."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._hooks = []

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def _register_hooks(self):
        self._hooks = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_backward_hook(self._save_gradient),
        ]

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        """Generate Grad-CAM heatmap. Returns (H, W) numpy array."""
        self.model.eval()
        self._register_hooks()
        try:
            output = self.model(input_tensor)
            if target_class is None:
                target_class = output.argmax(dim=1).item()
            self.model.zero_grad()
            output[0, target_class].backward()
            # Global average pooling of gradients as weights
            weights = self.gradients.mean(dim=(2, 3))  # (1, C)
            cam = (weights[:, :, None, None] * self.activations).sum(dim=1, keepdim=True)
            cam = torch.relu(cam)
            cam = cam.squeeze().cpu().numpy()
            # Resize to input spatial size (224x224)
            import cv2
            cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            return cam
        finally:
            self._remove_hooks()


def get_gradcam_layer(model: nn.Module):
    """Get layer4 from ResNet50 for Grad-CAM."""
    if hasattr(model, "layer4"):
        return model.layer4
    # Fallback: traverse children
    for name, child in model.named_children():
        if "layer4" in name or name == "4":
            return child
    raise AttributeError("Could not find layer4 in model")


def overlay_heatmap(img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Overlay heatmap on image. img and heatmap should be (H,W) or (H,W,3)."""
    import cv2
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay = (alpha * heatmap_colored + (1 - alpha) * img).astype(np.uint8)
    return overlay


def extract_penultimate_features(model: nn.Module, input_tensor: torch.Tensor) -> np.ndarray:
    """Extract penultimate-layer (pre-fc) features from ResNet50."""
    features = []

    def hook(module, input, output):
        features.append(output.detach().flatten(1).cpu().numpy())

    handle = model.avgpool.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_tensor)
        return features[0]
    finally:
        handle.remove()
