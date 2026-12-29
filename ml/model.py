"""Model builders for Module 2 (DenseNet-121 baseline and optional ConvNeXt-Tiny / ViT)."""

from __future__ import annotations

from ml.constants import FINDING_NAMES

SUPPORTED_ARCHITECTURES = ("densenet121", "convnext_tiny", "vit_small_patch16_224")


def build_classifier(
    architecture: str = "densenet121",
    num_classes: int = len(FINDING_NAMES),
    pretrained: bool = True,
):
    """Create a multi-label chest X-ray classifier using timm."""
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture {architecture!r}. Choose from {SUPPORTED_ARCHITECTURES}."
        )
    import timm

    return timm.create_model(
        architecture,
        pretrained=pretrained,
        num_classes=num_classes,
    )


def get_gradcam_target_layer(model, architecture: str = "densenet121"):
    """Return the last spatial feature layer appropriate for Grad-CAM."""
    if architecture == "densenet121":
        return model.features[-1]
    if architecture == "convnext_tiny":
        return model.stages[-1].blocks[-1]
    raise ValueError(f"Grad-CAM target layer not configured for {architecture!r}.")
