"""Image quality gate and lightweight chest X-ray plausibility check (V3 Section 5.7).

Rejects overly blurry, severely under/over-exposed, or obviously non-X-ray color photos
before running the diagnostic research model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from PIL import Image, ImageFilter, ImageStat


@dataclass(frozen=True)
class QualityCheckResult:
    accepted: bool
    status: str  # accepted | rejected_blur | rejected_exposure | rejected_not_cxr
    message: str
    blur_score: float
    mean_brightness: float
    clipped_ratio: float
    colorfulness: float


def _estimate_blur_score(gray_image: Image.Image) -> float:
    """Variance of Laplacian proxy using PIL edge kernel (no OpenCV required)."""
    lap_kernel = ImageFilter.Kernel(
        size=(3, 3),
        kernel=(0, 1, 0, 1, -4, 1, 0, 1, 0),
        scale=1,
        offset=128,
    )
    edge_img = gray_image.filter(lap_kernel)
    stat = ImageStat.Stat(edge_img)
    return float(stat.var[0])


def _estimate_clipped_ratio(gray_image: Image.Image) -> float:
    """Fraction of pixels that are nearly pure black (<=5) or pure white (>=250)."""
    hist = gray_image.histogram()
    total = max(sum(hist), 1)
    dark = sum(hist[:6])
    bright = sum(hist[250:])
    return float((dark + bright) / total)


def _estimate_colorfulness(rgb_image: Image.Image) -> float:
    """Mean per-pixel RGB channel spread (X-ray films are near-grayscale)."""
    r, g, b = rgb_image.split()
    r_mean, g_mean, b_mean = (
        ImageStat.Stat(r).mean[0],
        ImageStat.Stat(g).mean[0],
        ImageStat.Stat(b).mean[0],
    )
    r_std, g_std, b_std = (
        ImageStat.Stat(r).stddev[0],
        ImageStat.Stat(g).stddev[0],
        ImageStat.Stat(b).stddev[0],
    )
    spread = abs(r_mean - g_mean) + abs(g_mean - b_mean) + abs(r_mean - b_mean)
    std_spread = abs(r_std - g_std) + abs(g_std - b_std) + abs(r_std - b_std)
    return float(spread + 0.5 * std_spread)


def check_xray_quality(
    image: Image.Image,
    min_blur_score: float = 15.0,
    min_brightness: float = 25.0,
    max_brightness: float = 230.0,
    max_clipped_ratio: float = 0.85,
    max_colorfulness: float = 45.0,
    cxr_classifier: Optional[Callable[[Image.Image], bool]] = None,
) -> QualityCheckResult:
    """Run blur, exposure, and chest-X-ray gate checks on an uploaded image."""
    rgb = image.convert("RGB").resize((256, 256))
    gray = rgb.convert("L")

    blur_score = round(_estimate_blur_score(gray), 2)
    mean_brightness = round(float(ImageStat.Stat(gray).mean[0]), 2)
    clipped_ratio = round(_estimate_clipped_ratio(gray), 4)
    colorfulness = round(_estimate_colorfulness(rgb), 2)

    if mean_brightness < min_brightness or mean_brightness > max_brightness or clipped_ratio > max_clipped_ratio:
        return QualityCheckResult(
            accepted=False,
            status="rejected_exposure",
            message="The photo is too dark, too bright, or washed out. Please retake with even lighting.",
            blur_score=blur_score,
            mean_brightness=mean_brightness,
            clipped_ratio=clipped_ratio,
            colorfulness=colorfulness,
        )

    if blur_score < min_blur_score:
        return QualityCheckResult(
            accepted=False,
            status="rejected_blur",
            message="The photo appears too blurry. Please hold the camera steady and retake.",
            blur_score=blur_score,
            mean_brightness=mean_brightness,
            clipped_ratio=clipped_ratio,
            colorfulness=colorfulness,
        )

    if colorfulness > max_colorfulness:
        return QualityCheckResult(
            accepted=False,
            status="rejected_not_cxr",
            message="This image does not look like a chest X-ray film (too much color). Please upload a frontal chest X-ray photo.",
            blur_score=blur_score,
            mean_brightness=mean_brightness,
            clipped_ratio=clipped_ratio,
            colorfulness=colorfulness,
        )

    if cxr_classifier is not None and not cxr_classifier(rgb):
        return QualityCheckResult(
            accepted=False,
            status="rejected_not_cxr",
            message="The image gate did not recognize this as a frontal chest X-ray. Please retake.",
            blur_score=blur_score,
            mean_brightness=mean_brightness,
            clipped_ratio=clipped_ratio,
            colorfulness=colorfulness,
        )

    return QualityCheckResult(
        accepted=True,
        status="accepted",
        message="Image passed basic quality checks.",
        blur_score=blur_score,
        mean_brightness=mean_brightness,
        clipped_ratio=clipped_ratio,
        colorfulness=colorfulness,
    )
