"""Built-in MRI/CT image preprocessing & enhancement filters for the ML pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from neuroview.ml.base import BaseMLProcessor, ProcessorParamSpec


class BiasFieldCorrector(BaseMLProcessor):
    """Low-frequency MRI illumination / coil sensitivity inhomogeneity normalization."""

    id = "bias_field"
    name = "MRI Bias-Field Normalization"
    description = "Corrects surface-coil intensity shading (homomorphic low-frequency normalization)."
    param_specs = (
        ProcessorParamSpec("sigma", "Field Sigma", 4.0, 64.0, 24.0, step=1.0, decimals=0, suffix=" px"),
        ProcessorParamSpec("bg_percentile", "BG Threshold", 1.0, 45.0, 15.0, step=1.0, decimals=0, suffix="%"),
    )

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        default_sigma = max(min(arr.shape) / 8.0, 12.0)
        sigma = float(params.get("sigma", default_sigma))
        bg_pct = float(np.clip(params.get("bg_percentile", 15.0), 0.0, 90.0))
        bg_thresh = float(np.percentile(arr, bg_pct))
        fg = arr > bg_thresh
        if not np.any(fg):
            return arr.copy()

        # Estimate smooth bias field only over foreground signal
        fg_mean = float(np.mean(arr[fg]))
        filled = np.where(fg, arr, fg_mean)
        bias = ndimage.gaussian_filter(filled, sigma=max(sigma, 1.0))
        bias = np.maximum(bias, max(fg_mean * 0.15, 1e-3))
        corrected = np.where(fg, arr * (fg_mean / bias), arr)
        return corrected.astype(np.float32)


class CLAHEEnhancer(BaseMLProcessor):
    """Tile-free local contrast enhancement (adaptive local histogram / z-score equalization)."""

    id = "clahe"
    name = "Adaptive Local Contrast (CLAHE)"
    description = "Enhances subtle tissue boundaries and cortical structures while preserving dynamic range."
    param_specs = (
        ProcessorParamSpec("strength", "Strength", 0.05, 1.0, 0.45, step=0.05, decimals=2),
        ProcessorParamSpec("window_size", "Window Size", 7.0, 65.0, 25.0, step=2.0, decimals=0, suffix=" px"),
    )

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        strength = float(np.clip(params.get("strength", 0.45), 0.0, 1.0))
        default_win = max(min(arr.shape) // 10, 9)
        win = max(3, int(round(float(params.get("window_size", default_win)))))
        lo, hi = float(np.min(arr)), float(np.max(arr))
        span = max(hi - lo, 1e-4)
        norm = (arr - lo) / span

        # Tile-free local contrast enhancement preserving bright focal pathology tails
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
    param_specs = (
        ProcessorParamSpec("sigma_spatial", "Spatial Sigma", 0.4, 5.0, 1.2, step=0.1, decimals=1, suffix=" px"),
        ProcessorParamSpec("edge_percentile", "Edge Threshold", 50.0, 99.0, 85.0, step=1.0, decimals=0, suffix="%"),
    )

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        sigma_s = max(0.1, float(params.get("sigma_spatial", 1.2)))
        edge_pct = float(np.clip(params.get("edge_percentile", 85.0), 10.0, 99.9))
        smooth = ndimage.gaussian_filter(arr, sigma=sigma_s)
        diff = np.abs(arr - smooth)
        edge_scale = max(float(np.percentile(diff, edge_pct)), 1e-3)
        weight = np.exp(-((diff / edge_scale) ** 2))
        out = weight * smooth + (1.0 - weight) * arr
        return out.astype(np.float32)


class UnsharpEnhancer(BaseMLProcessor):
    """Subtle clinical unsharp masking to sharpen fine anatomical boundaries."""

    id = "sharpen"
    name = "Detail Sharpening"
    description = "Highlights fine cortical sulci, trabeculae, and vessel edges."
    param_specs = (
        ProcessorParamSpec("amount", "Amount", 0.1, 2.5, 0.65, step=0.05, decimals=2),
        ProcessorParamSpec("sigma", "Radius Sigma", 0.4, 4.0, 1.2, step=0.1, decimals=1, suffix=" px"),
    )

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        amount = float(params.get("amount", 0.65))
        sigma = max(0.1, float(params.get("sigma", 1.2)))
        blurred = ndimage.gaussian_filter(arr, sigma=sigma)
        out = arr + amount * (arr - blurred)
        return np.clip(out, float(arr.min()), float(arr.max())).astype(np.float32)


class GammaContrastEnhancer(BaseMLProcessor):
    """Nonlinear gamma curve & percentile window compression for soft-tissue contrast shaping."""

    id = "gamma_contrast"
    name = "Gamma & Contrast Curve"
    description = "Applies nonlinear gamma tone mapping with optional low/high percentile clipping."
    param_specs = (
        ProcessorParamSpec("gamma", "Gamma", 0.30, 2.50, 0.80, step=0.05, decimals=2),
        ProcessorParamSpec("clip_pct", "Clip Tail", 0.0, 10.0, 1.0, step=0.5, decimals=1, suffix="%"),
    )

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        gamma = float(np.clip(params.get("gamma", 0.80), 0.1, 5.0))
        clip_pct = float(np.clip(params.get("clip_pct", 1.0), 0.0, 20.0))
        lo = float(np.percentile(arr, clip_pct)) if clip_pct > 0.0 else float(arr.min())
        hi = float(np.percentile(arr, 100.0 - clip_pct)) if clip_pct > 0.0 else float(arr.max())
        span = max(hi - lo, 1e-4)
        norm = np.clip((arr - lo) / span, 0.0, 1.0)
        mapped = np.power(norm, gamma)
        orig_lo, orig_hi = float(arr.min()), float(arr.max())
        return (mapped * max(orig_hi - orig_lo, 1e-4) + orig_lo).astype(np.float32)


class IntensityThresholdMaskProcessor(BaseMLProcessor):
    """Interactive tissue intensity band isolation (threshold masking with adjustable background dimming)."""

    id = "threshold_mask"
    name = "Intensity Band Threshold"
    description = "Isolates structures within a normalized intensity band [Low%, High%] while dimming background."
    param_specs = (
        ProcessorParamSpec("low_pct", "Low Thresh", 0.0, 95.0, 45.0, step=1.0, decimals=0, suffix="%"),
        ProcessorParamSpec("high_pct", "High Thresh", 5.0, 100.0, 100.0, step=1.0, decimals=0, suffix="%"),
        ProcessorParamSpec("bg_dim", "BG Dimming", 0.0, 1.0, 0.75, step=0.05, decimals=2),
    )

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        lo_p = float(np.clip(params.get("low_pct", 45.0), 0.0, 99.0))
        hi_p = float(np.clip(params.get("high_pct", 100.0), lo_p + 1.0, 100.0))
        bg_dim = float(np.clip(params.get("bg_dim", 0.75), 0.0, 1.0))

        vmin, vmax = float(arr.min()), float(arr.max())
        span = max(vmax - vmin, 1e-4)
        t_lo = vmin + (lo_p / 100.0) * span
        t_hi = vmin + (hi_p / 100.0) * span
        in_band = (arr >= t_lo) & (arr <= t_hi)
        dimmed = vmin + (arr - vmin) * (1.0 - bg_dim)
        return np.where(in_band, arr, dimmed).astype(np.float32)


class EdgeGradientHighlighter(BaseMLProcessor):
    """Sobel gradient magnitude edge highlighter for crisp cortical, osseous, and vascular boundaries."""

    id = "edge_highlight"
    name = "Gradient Edge Highlight"
    description = "Overlays Gaussian-smoothed Sobel gradient magnitude to accentuate anatomical edges."
    param_specs = (
        ProcessorParamSpec("blend", "Edge Blend", 0.05, 1.0, 0.35, step=0.05, decimals=2),
        ProcessorParamSpec("sigma", "Pre-Smooth", 0.5, 3.0, 1.0, step=0.1, decimals=1, suffix=" px"),
    )

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        blend = float(np.clip(params.get("blend", 0.35), 0.0, 1.0))
        sigma = max(0.2, float(params.get("sigma", 1.0)))
        sm = ndimage.gaussian_filter(arr, sigma=sigma)
        gx = ndimage.sobel(sm, axis=1)
        gy = ndimage.sobel(sm, axis=0)
        mag = np.hypot(gx, gy)
        mag_max = max(float(np.percentile(mag, 99.5)), 1e-4)
        mag_scaled = np.clip(mag / mag_max, 0.0, 1.0) * max(float(arr.max() - arr.min()), 1e-4)
        out = arr + blend * mag_scaled
        return np.clip(out, float(arr.min()), float(arr.max())).astype(np.float32)


class MorphologicalFilterProcessor(BaseMLProcessor):
    """Grayscale morphological White Top-Hat & Median filter for focal lesion/vessel enhancement."""

    id = "morph_filter"
    name = "Morphological Top-Hat"
    description = "Applies grayscale white top-hat filtering to accentuate small bright focal structures and vessels."
    param_specs = (
        ProcessorParamSpec("kernel_size", "Kernel Size", 3.0, 15.0, 7.0, step=2.0, decimals=0, suffix=" px"),
        ProcessorParamSpec("strength", "Enhancement", 0.10, 1.50, 0.60, step=0.05, decimals=2),
    )

    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        arr = image.astype(np.float32, copy=False)
        k = max(3, int(round(float(params.get("kernel_size", 7.0)))))
        if k % 2 == 0:
            k += 1
        strength = float(np.clip(params.get("strength", 0.60), 0.0, 2.0))
        tophat = ndimage.white_tophat(arr, size=(k, k))
        out = arr + strength * tophat
        return np.clip(out, float(arr.min()), float(arr.max())).astype(np.float32)

