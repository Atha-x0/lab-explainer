"""Image preprocessing and smartphone-photo robustness augmentations (V3 Section 5.3).

Simulates realistic artifacts when photographing printed chest X-ray films:
glare, blur, tilt/perspective, shadows, moire banding, JPEG compression, and brightness shifts.
"""

from __future__ import annotations

import math
from typing import Any

from ml.constants import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def _apply_synthetic_glare(image, rng):
    import numpy as np

    h, w = image.shape[:2]
    cx = int(rng.uniform(0.15, 0.85) * w)
    cy = int(rng.uniform(0.15, 0.85) * h)
    radius = max(16, int(rng.uniform(0.12, 0.35) * min(h, w)))
    yy, xx = np.ogrid[:h, :w]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    mask = np.exp(-dist2 / (2.0 * (radius ** 2))).astype(np.float32)
    strength = float(rng.uniform(0.25, 0.65))
    out = image.astype(np.float32) + (255.0 * strength * mask[..., None])
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_synthetic_shadow(image, rng):
    import numpy as np

    h, w = image.shape[:2]
    angle = float(rng.uniform(0, 2 * math.pi))
    yy, xx = np.mgrid[:h, :w]
    grad = np.cos(angle) * (xx / max(w, 1) - 0.5) + np.sin(angle) * (yy / max(h, 1) - 0.5)
    offset = float(rng.uniform(-0.2, 0.2))
    darkness = float(rng.uniform(0.45, 0.78))
    shadow = np.where(grad > offset, darkness, 1.0).astype(np.float32)
    return np.clip(image.astype(np.float32) * shadow[..., None], 0, 255).astype(np.uint8)


def _apply_synthetic_moire(image, rng):
    import numpy as np

    h, w = image.shape[:2]
    freq = float(rng.uniform(12.0, 38.0))
    angle = float(rng.uniform(0, math.pi))
    amp = float(rng.uniform(6.0, 18.0))
    yy, xx = np.mgrid[:h, :w]
    coord = (xx * math.cos(angle) + yy * math.sin(angle)) / max(min(h, w), 1)
    pattern = (amp * np.sin(2.0 * math.pi * freq * coord)).astype(np.float32)
    return np.clip(image.astype(np.float32) + pattern[..., None], 0, 255).astype(np.uint8)


def build_eval_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> Any:
    """Deterministic validation/test transform (resize + ImageNet normalize + tensor)."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_baseline_train_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> Any:
    """Light baseline training transform for digital CheXpert (E1)."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_photo_robust_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> Any:
    """Phone-photo robustness transform for V3 robust model (E3)."""
    import albumentations as A
    import numpy as np
    from albumentations.pytorch import ToTensorV2

    class GlareShadowMoire(A.ImageOnlyTransform):
        def __init__(self, p: float = 0.5):
            super().__init__(p=p)
            self._rng = np.random.default_rng()

        def apply(self, img, **params):
            out = img
            if self._rng.random() < 0.6:
                out = _apply_synthetic_glare(out, self._rng)
            if self._rng.random() < 0.6:
                out = _apply_synthetic_shadow(out, self._rng)
            if self._rng.random() < 0.45:
                out = _apply_synthetic_moire(out, self._rng)
            return out

    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.Perspective(scale=(0.03, 0.08), p=0.55),
            A.Rotate(limit=10, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MotionBlur(blur_limit=5, p=1.0),
                ],
                p=0.4,
            ),
            GlareShadowMoire(p=0.65),
            A.ImageCompression(quality_range=(35, 85), p=0.55),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
