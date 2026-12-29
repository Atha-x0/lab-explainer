"""Grad-CAM attention heatmap overlay helper (V3 Section 5.8).

Always label Grad-CAM outputs as 'model attention, not proof of disease'.
"""

from __future__ import annotations

from typing import Optional

from ml.model import get_gradcam_target_layer


def generate_gradcam_overlay(
    model,
    input_tensor,
    rgb_image_uint8,
    target_class_idx: int,
    architecture: str = "densenet121",
    colormap: Optional[int] = None,
):
    """Return an RGB uint8 Grad-CAM overlay image for target_class_idx."""
    import cv2
    import numpy as np
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    target_layer = get_gradcam_target_layer(model, architecture=architecture)
    targets = [ClassifierOutputTarget(target_class_idx)]
    rgb_float = np.clip(rgb_image_uint8.astype(np.float32) / 255.0, 0.0, 1.0)

    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    cmap = colormap if colormap is not None else cv2.COLORMAP_JET
    overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True, colormap=cmap)
    return overlay
