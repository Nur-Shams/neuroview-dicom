"""3D Volume construction, orthogonal MPR reslicing, and interactive 3D volume rendering."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from neuroview.core.geometry import slice_position_along_normal
from neuroview.core.models import SeriesData


@dataclass
class Volume3D:
    """3D medical image volume stored in `(Z, Y, X)` float32 layout with physical voxel spacing (mm)."""

    data: np.ndarray  # shape (Z, Y, X), float32
    spacing_mm: tuple[float, float, float]  # (dz, dy, dx) in mm
    series_uid: str
    series_description: str
    modality: str
    default_window: float
    default_level: float

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.data.shape[0]), int(self.data.shape[1]), int(self.data.shape[2]))

    def extract_mpr_slice(
        self,
        plane: str,
        index: int,
        slab_thickness: int = 1,
        slab_mode: str = "MIP",
    ) -> tuple[np.ndarray, tuple[float, float]]:
        """Extract an orthogonal 2D slice `(image_2d, (row_spacing_mm, col_spacing_mm))`.

        plane: 'axial' (Z), 'coronal' (Y), or 'sagittal' (X).
        slab_thickness: number of slices to combine (1 = single slice, >1 = thick slab MIP/AvgIP/MinIP).
        """
        nz, ny, nx = self.shape
        dz, dy, dx = self.spacing_mm
        half = max(0, (int(slab_thickness) - 1) // 2)

        def _combine(slab: np.ndarray, axis: int) -> np.ndarray:
            if slab.shape[axis] <= 1:
                return np.take(slab, 0, axis=axis)
            mode = slab_mode.upper()
            if mode == "MINIP":
                return np.min(slab, axis=axis)
            if mode in ("AVG", "AVGIP", "MEAN"):
                return np.mean(slab, axis=axis)
            return np.max(slab, axis=axis)

        p = plane.lower()
        if p == "axial":
            idx = max(0, min(index, nz - 1))
            lo, hi = max(0, idx - half), min(nz, idx + half + 1)
            img = _combine(self.data[lo:hi, :, :], axis=0)
            return (np.ascontiguousarray(img, dtype=np.float32), (dy, dx))
        if p == "coronal":
            idx = max(0, min(index, ny - 1))
            lo, hi = max(0, idx - half), min(ny, idx + half + 1)
            img = _combine(self.data[:, lo:hi, :], axis=1)
            # Flip Z so Superior (Head) is at the top of the screen
            img = img[::-1, :]
            return (np.ascontiguousarray(img, dtype=np.float32), (dz, dx))
        if p == "sagittal":
            idx = max(0, min(index, nx - 1))
            lo, hi = max(0, idx - half), min(nx, idx + half + 1)
            img = _combine(self.data[:, :, lo:hi], axis=2)
            # Flip Z so Superior (Head) is at the top of the screen
            img = img[::-1, :]
            return (np.ascontiguousarray(img, dtype=np.float32), (dz, dy))

        raise ValueError(f"Unsupported MPR plane: {plane!r}")


def build_volume_from_series(series: SeriesData) -> Volume3D | None:
    """Stack compatible 2D slices of a SeriesData into a 3D float32 Volume3D."""
    if not series.slices:
        return None

    # Use slices matching the modal (rows, cols) shape so localizer/scout outliers never crash stacking
    shape_counts: dict[tuple[int, int], int] = {}
    for sl in series.slices:
        sh = (sl.rows, sl.cols)
        shape_counts[sh] = shape_counts.get(sh, 0) + 1
    target_shape = max(shape_counts.items(), key=lambda kv: kv[1])[0]

    compatible = [sl for sl in series.slices if (sl.rows, sl.cols) == target_shape]
    if not compatible:
        return None

    data = np.stack([sl.pixel_array for sl in compatible], axis=0).astype(np.float32, copy=False)

    ref = compatible[len(compatible) // 2]
    dy, dx = ref.pixel_spacing

    # Compute accurate physical Z spacing from adjacent IPP projections
    dz = ref.spacing_between_slices or ref.slice_thickness or dy
    if len(compatible) >= 2:
        positions = [slice_position_along_normal(s) for s in compatible]
        diffs = [abs(positions[i + 1] - positions[i]) for i in range(len(positions) - 1)]
        pos_diffs = [d for d in diffs if d > 1e-3]
        if pos_diffs:
            dz = float(np.median(pos_diffs))
    dz = max(float(dz), 0.1)

    from neuroview.core.windowing import compute_auto_window

    ww, wl = compute_auto_window(data, ref.window_width, ref.window_center, prefer_dicom=True)

    return Volume3D(
        data=np.ascontiguousarray(data, dtype=np.float32),
        spacing_mm=(dz, max(float(dy), 0.05), max(float(dx), 0.05)),
        series_uid=series.series_instance_uid,
        series_description=series.display_title,
        modality=series.modality,
        default_window=ww,
        default_level=wl,
    )


class VolumeRaycaster3D:
    """Zero-crash, CPU-vectorized interactive 3D Volume Renderer (MIP, MinIP, AvgIP, Surface).

    Resamples the volume once to an isotropic physical grid for smooth interactive 360-degree
    rotation without requiring fragile OpenGL drivers.
    """

    RENDER_MODES = ("MIP", "Shaded Surface", "AvgIP", "MinIP")

    def __init__(self, volume: Volume3D, max_dim: int = 128) -> None:
        self.volume = volume
        self._iso_volume = self._build_isotropic_volume(volume, max_dim=max_dim)
        # Pre-normalize to [0, 1] float32 for fast threshold/shading
        lo = float(np.percentile(self._iso_volume, 1.0))
        hi = float(np.percentile(self._iso_volume, 99.8))
        span = max(hi - lo, 1e-4)
        self._iso_norm = np.clip((self._iso_volume - lo) / span, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _build_isotropic_volume(volume: Volume3D, max_dim: int = 128) -> np.ndarray:
        nz, ny, nx = volume.shape
        dz, dy, dx = volume.spacing_mm
        phys = np.array([nz * dz, ny * dy, nx * dx], dtype=np.float64)
        max_phys = float(np.max(phys))
        if max_phys <= 0:
            return volume.data.copy()

        target_dims = np.maximum(np.round(phys / max_phys * max_dim).astype(int), 4)
        zoom_factors = (
            target_dims[0] / max(nz, 1),
            target_dims[1] / max(ny, 1),
            target_dims[2] / max(nx, 1),
        )
        # Flip Z so Superior is up (row 0)
        vol = volume.data[::-1, :, :]
        iso = ndimage.zoom(vol, zoom=zoom_factors, order=1, mode="nearest")
        return np.ascontiguousarray(iso, dtype=np.float32)

    def render(
        self,
        azimuth_deg: float = 0.0,
        elevation_deg: float = 15.0,
        mode: str = "MIP",
        threshold: float = 0.28,
        output_size: int = 256,
        fast_preview: bool = False,
    ) -> np.ndarray:
        """Render a 2D float32 image (range 0..1) from the specified 3D viewing angles.

        Uses affine-rotated orthogonal projection + surface shading for real-time speed.
        """
        vol = self._iso_norm
        if fast_preview and max(vol.shape) > 72:
            step = max(1, max(vol.shape) // 72)
            vol = vol[::step, ::step, ::step]

        # Build 3D rotation matrix (azimuth around Z/vertical axis, elevation around X/horizontal axis)
        az = math.radians(azimuth_deg)
        el = math.radians(elevation_deg)
        cz, sz = math.cos(az), math.sin(az)
        cx, sx = math.cos(el), math.sin(el)

        # In our (Z, Y, X) array: axis 0 = vertical (Z), axis 1 = depth (Y), axis 2 = horizontal (X)
        # Rotate around vertical axis 0 (azimuth), then tilt around horizontal axis 2 (elevation)
        rot_az = np.array(
            [[1.0, 0.0, 0.0], [0.0, cz, -sz], [0.0, sz, cz]],
            dtype=np.float64,
        )
        rot_el = np.array(
            [[cx, -sx, 0.0], [sx, cx, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        rot = rot_el @ rot_az

        center = (np.array(vol.shape, dtype=np.float64) - 1.0) * 0.5
        # Inverse rotation for scipy.ndimage.affine_transform
        inv_rot = rot.T
        offset = center - inv_rot @ center

        rotated = ndimage.affine_transform(
            vol,
            matrix=inv_rot,
            offset=offset,
            order=1,
            mode="constant",
            cval=0.0,
        )

        # Project along depth axis (axis 1 = Y) -> produces (Z, X) image
        m = mode.lower()
        if m == "minip":
            # Mask background zeros so MinIP focuses on tissue
            masked = np.where(rotated > 0.04, rotated, 1.0)
            proj = np.min(masked, axis=1)
            proj = np.where(np.max(rotated, axis=1) > 0.04, proj, 0.0)
        elif m == "avgip":
            proj = np.mean(rotated, axis=1)
            mx = float(np.max(proj))
            if mx > 1e-4:
                proj = proj / mx
        elif "surface" in m:
            proj = self._render_shaded_surface(rotated, threshold=threshold)
        else:  # MIP
            proj = np.max(rotated, axis=1)

        # Resize smoothly to requested output_size while preserving aspect ratio inside square canvas
        if output_size > 0 and max(proj.shape) != output_size:
            h, w = proj.shape
            scale = output_size / max(h, w, 1)
            proj = ndimage.zoom(proj, zoom=scale, order=1, mode="nearest")

        return np.clip(proj, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _render_shaded_surface(rotated: np.ndarray, threshold: float = 0.28) -> np.ndarray:
        """Fast first-hit isosurface raycast with Phong-like gradient + depth shading."""
        nz, ny, nx = rotated.shape
        t = float(np.clip(threshold, 0.05, 0.95))
        hits = rotated >= t
        any_hit = np.any(hits, axis=1)
        depth_idx = np.argmax(hits, axis=1)  # (Z, X)

        # Depth cueing (front = brighter, back = darker)
        depth_norm = 1.0 - (depth_idx.astype(np.float32) / max(ny - 1, 1))

        # Estimate surface normal from depth map gradient (fast screen-space normal)
        dz_g, dx_g = np.gradient(depth_idx.astype(np.float32))
        nx_v = -dx_g
        nz_v = -dz_g
        ny_v = np.full_like(nx_v, 2.2)
        n_len = np.sqrt(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v) + 1e-6
        nx_v /= n_len
        ny_v /= n_len
        nz_v /= n_len

        # Key light from upper-left-front + subtle rim/ambient
        lx, ly, lz = -0.35, 0.85, -0.38
        l_len = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / l_len, ly / l_len, lz / l_len

        diffuse = np.clip(nx_v * lx + ny_v * ly + nz_v * lz, 0.0, 1.0)
        # Specular highlight (Blinn-Phong half-vector with view=(0,1,0))
        hx, hy, hz = lx, ly + 1.0, lz
        h_len = math.sqrt(hx * hx + hy * hy + hz * hz)
        spec = np.power(np.clip((nx_v * hx + ny_v * hy + nz_v * hz) / h_len, 0.0, 1.0), 16.0)

        shaded = (0.18 + 0.68 * diffuse + 0.25 * spec) * (0.45 + 0.55 * depth_norm)
        return np.where(any_hit, np.clip(shaded, 0.0, 1.0), 0.0).astype(np.float32)
