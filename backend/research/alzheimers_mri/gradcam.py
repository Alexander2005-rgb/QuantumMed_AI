"""3D Grad-CAM Attribution for Volumetric Alzheimer's MRI Classifiers (Phase 9.7)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM3D:
    """Compute 3D Gradient-weighted Class Activation Maps for a target Conv3d layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, volume_tensor: torch.Tensor) -> np.ndarray:
        """Generate a normalized [0, 1] 3D Grad-CAM heatmap matching input spatial dims.

        Args:
            volume_tensor: Tensor of shape (1, 1, D, H, W).
        """
        if volume_tensor.ndim != 5 or volume_tensor.shape[0] != 1:
            raise ValueError(f"Expected shape (1, 1, D, H, W), got {tuple(volume_tensor.shape)}")

        self.model.eval()
        self.model.zero_grad()

        logits = self.model(volume_tensor)
        score = logits.squeeze()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

        # Global average pooling over spatial dims (D, H, W)
        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=volume_tensor.shape[2:],
            mode="trilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        max_val = float(cam_np.max())
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        return cam_np
