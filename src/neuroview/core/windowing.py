"""Window/Level mapping, auto-windowing, clinical presets, and LUT colormaps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class WindowPreset:
    """Named clinical Window/Level preset."""

    name: str
    window: float | None  # None means Auto
    level: float | None
    modality_hint: str = "ALL"


WL_PRESETS: tuple[WindowPreset, ...] = (
    WindowPreset("Auto", None, None, "ALL"),
    WindowPreset("MR Brain / T2", 2200.0, 1050.0, "MR"),
    WindowPreset("MR T1 / Soft", 1200.0, 600.0, "MR"),
    WindowPreset("MR STIR / FLAIR", 1800.0, 850.0, "MR"),
    WindowPreset("MR High Contrast", 900.0, 450.0, "MR"),
    WindowPreset("CT Brain", 80.0, 40.0, "CT"),
    WindowPreset("CT Subdural", 200.0, 75.0, "CT"),
    WindowPreset("CT Soft Tissue", 400.0, 40.0, "CT"),
    WindowPreset("CT Lung", 1500.0, -600.0, "CT"),
    WindowPreset("CT Bone", 2000.0, 500.0, "CT"),
)


def compute_auto_window(
    pixel_array: np.ndarray,
    dicom_window: float | None = None,
    dicom_level: float | None = None,
    prefer_dicom: bool = True,
) -> tuple[float, float]:
    """Compute robust (window_width, window_center) for any 2D/3D medical image."""
    if (
        prefer_dicom
        and dicom_window is not None
        and dicom_level is not None
        and np.isfinite(dicom_window)
        and np.isfinite(dicom_level)
        and dicom_window > 1e-3
    ):
        return (float(dicom_window), float(dicom_level))

    finite = pixel_array[np.isfinite(pixel_array)]
    if finite.size == 0:
        return (1.0, 0.0)

    # Ignore exact zero/background air when computing MRI robust percentiles
    non_bg = finite[finite > (float(finite.min()) + 1e-4)]
    sample = non_bg if non_bg.size > max(64, finite.size // 20) else finite

    lo = float(np.percentile(sample, 1.0))
    hi = float(np.percentile(sample, 99.5))
    if hi <= lo:
        lo = float(finite.min())
        hi = float(finite.max())
    width = max(hi - lo, 1.0)
    center = (hi + lo) * 0.5
    return (width, center)


def apply_window_level(
    pixel_array: np.ndarray,
    window: float,
    level: float,
    invert: bool = False,
) -> np.ndarray:
    """Fast vectorized Window/Level transform returning contiguous uint8 (0..255)."""
    w = max(float(window), 1e-4)
    low = float(level) - 0.5 * w
    scale = 255.0 / w

    out = (pixel_array.astype(np.float32, copy=False) - np.float32(low)) * np.float32(scale)
    np.clip(out, 0.0, 255.0, out=out)
    u8 = out.astype(np.uint8)
    if invert:
        np.subtract(255, u8, out=u8)
    return np.ascontiguousarray(u8)


def _build_lut(anchors: list[tuple[float, int, int, int]]) -> np.ndarray:
    """Interpolate (position 0..1, R, G, B) control points into a (256, 3) uint8 LUT."""
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    pos = np.array([a[0] for a in anchors], dtype=np.float64)
    r = np.interp(xs, pos, [a[1] for a in anchors])
    g = np.interp(xs, pos, [a[2] for a in anchors])
    b = np.interp(xs, pos, [a[3] for a in anchors])
    lut = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


_LUT_TABLE: dict[str, np.ndarray] = {
    "Grayscale": _build_lut([(0.0, 0, 0, 0), (1.0, 255, 255, 255)]),
    "Bone": _build_lut([
        (0.0, 0, 0, 0),
        (0.375, 84, 84, 116),
        (0.75, 167, 199, 199),
        (1.0, 255, 255, 255),
    ]),
    "Hot": _build_lut([
        (0.0, 0, 0, 0),
        (0.35, 210, 0, 0),
        (0.72, 255, 190, 0),
        (1.0, 255, 255, 255),
    ]),
    "Inferno": _build_lut([
        (0.0, 0, 0, 4),
        (0.25, 87, 16, 110),
        (0.5, 188, 55, 84),
        (0.75, 249, 142, 9),
        (1.0, 252, 255, 164),
    ]),
    "Viridis": _build_lut([
        (0.0, 68, 1, 84),
        (0.25, 59, 82, 139),
        (0.5, 33, 145, 140),
        (0.75, 94, 201, 98),
        (1.0, 253, 231, 37),
    ]),
    "Cyan-Blue": _build_lut([
        (0.0, 0, 0, 0),
        (0.35, 10, 60, 120),
        (0.7, 25, 180, 220),
        (1.0, 240, 255, 255),
    ]),
    "Jet": _build_lut([
        (0.0, 0, 0, 128),
        (0.25, 0, 80, 255),
        (0.5, 0, 220, 180),
        (0.75, 255, 210, 0),
        (1.0, 190, 0, 0),
    ]),
}

COLORMAPS: tuple[str, ...] = tuple(_LUT_TABLE.keys())


def apply_colormap(gray_u8: np.ndarray, colormap_name: str = "Grayscale") -> np.ndarray:
    """Map uint8 (H, W) grayscale image to contiguous uint8 (H, W, 3) RGB."""
    lut = _LUT_TABLE.get(colormap_name, _LUT_TABLE["Grayscale"])
    rgb = lut[gray_u8]
    return np.ascontiguousarray(rgb)
