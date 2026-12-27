"""Built-in MRI/CT image preprocessing & enhancement filters for the ML pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from neuroview.ml.base import BaseMLProcessor


class BiasFieldCorrector(BaseMLProcessor):
    """Low-frequency MRI illumination / coil sensitivity inhomogeneity normalization."""

    id = "bias_field"
    name = "MRI Bias-Field Normalization"
    description = "Corrects surface-coil intensity shading (homomorphic low-frequency normalization)."

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        sigma = float(params.get("sigma", max(min(arr.shape) / 8.0, 12.0)))
        bg_thresh = float(np.percentile(arr, 15.0))
        fg = arr > bg_thresh
        if not np.any(fg):
            return arr.copy()

        # Estimate smooth bias field only over foreground signal
        fg_mean = float(np.mean(arr[fg]))
        filled = np.where(fg, arr, fg_mean)
        bias = ndimage.gaussian_filter(filled, sigma=sigma)
        bias = np.maximum(bias, max(fg_mean * 0.15, 1e-3))
        corrected = np.where(fg, arr * (fg_mean / bias), arr)
        return corrected.astype(np.float32)


class CLAHEEnhancer(BaseMLProcessor):
    """Tile-free local contrast enhancement (adaptive local histogram / z-score equalization)."""

    id = "clahe"
    name = "Adaptive Local Contrast (CLAHE)"
    description = "Enhances subtle tissue boundaries and cortical structures while preserving dynamic range."

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        strength = float(params.get("strength", 0.45))
        lo, hi = float(np.min(arr)), float(np.max(arr))
        span = max(hi - lo, 1e-4)
        norm = (arr - lo) / span

        # Tile-free local contrast enhancement preserving bright focal pathology tails
        win = max(min(arr.shape) // 10, 9)
        local_mean = ndimage.uniform_filter(norm, size=win)
        local_sq = ndimage.uniform_filter(norm * norm, size=win)
        local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 1e-4))
        enhanced = local_mean + (norm - local_mean) / np.maximum(local_std * 2.2, 0.45)
        enhanced = np.clip(enhanced, 0.0, 1.0)

        # Keep extreme hyperintense peaks intact so focal lesions aren't compressed
        blended = np.maximum((1.0 - strength) * norm + strength * enhanced, norm * 0.92)
        return (blended * span + lo).astype(np.float32)


class EdgePreservingDenoiser(BaseMLProcessor):
    """Edge-preserving MRI denoising (anisotropic bilateral-style approximation)."""

    id = "denoise"
    name = "Edge-Preserving Denoise"
    description = "Reduces Rician/Gaussian MRI noise while keeping anatomical edges sharp."

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        sigma_s = float(params.get("sigma_spatial", 1.2))
        smooth = ndimage.gaussian_filter(arr, sigma=sigma_s)
        diff = np.abs(arr - smooth)
        edge_scale = max(float(np.percentile(diff, 85.0)), 1e-3)
        weight = np.exp(-((diff / edge_scale) ** 2))
        out = weight * smooth + (1.0 - weight) * arr
        return out.astype(np.float32)


class UnsharpEnhancer(BaseMLProcessor):
    """Subtle clinical unsharp masking to sharpen fine anatomical boundaries."""

    id = "sharpen"
    name = "Detail Sharpening"
    description = "Highlights fine cortical sulci, trabeculae, and vessel edges."

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        amount = float(params.get("amount", 0.65))
        sigma = float(params.get("sigma", 1.2))
        blurred = ndimage.gaussian_filter(arr, sigma=sigma)
        out = arr + amount * (arr - blurred)
        return np.clip(out, float(arr.min()), float(arr.max())).astype(np.float32)
