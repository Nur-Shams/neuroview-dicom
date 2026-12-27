"""3D DICOM LPS patient geometry, oblique orientation labels, and localizer scout lines."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from neuroview.core.models import SliceData

# DICOM LPS axis direction letters: +X=Left, -X=Right, +Y=Posterior, -Y=Anterior, +Z=Head(Superior), -Z=Foot(Inferior)
_POS_LABELS = ("L", "P", "H")
_NEG_LABELS = ("R", "A", "F")


def direction_vector_to_label(vec: Sequence[float], threshold: float = 0.25) -> str:
    """Convert a 3D LPS unit direction vector to a clinical orientation label (e.g. 'AL', 'PR', 'RA', 'LP').

    Supports oblique planes just like Philips Ingenia/Achieva clinical viewers by
    combining dominant and secondary anatomical components above `threshold`.
    """
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return ""
    u = arr / norm

    # Sort axes by absolute magnitude descending
    order = np.argsort(np.abs(u))[::-1]
    parts: list[str] = []
    primary_mag = abs(u[order[0]])
    for idx in order:
        val = float(u[idx])
        mag = abs(val)
        if mag < threshold and parts:
            continue
        if mag < 0.05:
            continue
        # Only include secondary axis if meaningfully oblique relative to primary
        if parts and mag < primary_mag * 0.35:
            continue
        parts.append(_POS_LABELS[idx] if val >= 0 else _NEG_LABELS[idx])
        if len(parts) == 2:
            break
    return "".join(parts)


def compute_orientation_labels(
    iop: tuple[float, float, float, float, float, float] | None,
    rotation_deg: int = 0,
    flip_h: bool = False,
    flip_v: bool = False,
) -> dict[str, str]:
    """Compute top, bottom, left, and right anatomical edge labels for a 2D slice.

    Accounts for viewer rotation (multiples of 90 deg) and horizontal/vertical flips.
    Returns dict with keys: 'top', 'bottom', 'left', 'right'.
    """
    if iop is None or len(iop) != 6:
        return {"top": "", "bottom": "", "left": "", "right": ""}

    # Row cosine points along increasing column index (left -> right on image)
    row_cos = np.array(iop[0:3], dtype=np.float64)
    # Col cosine points along increasing row index (top -> bottom on image)
    col_cos = np.array(iop[3:6], dtype=np.float64)

    # Start with standard unrotated screen edges:
    # right = +row_cos, left = -row_cos, bottom = +col_cos, top = -col_cos
    right_v = row_cos.copy()
    bottom_v = col_cos.copy()

    # Apply flip before/after matching viewport transform:
    # Viewport transform order: flip_h, flip_v, then rotate clockwise by rotation_deg
    if flip_h:
        right_v = -right_v
    if flip_v:
        bottom_v = -bottom_v

    steps = (rotation_deg // 90) % 4
    for _ in range(steps):
        # 90 deg CW: old top becomes new right; old right becomes new bottom
        old_right = right_v
        old_bottom = bottom_v
        right_v = -old_bottom
        bottom_v = old_right

    return {
        "right": direction_vector_to_label(right_v),
        "left": direction_vector_to_label(-right_v),
        "bottom": direction_vector_to_label(bottom_v),
        "top": direction_vector_to_label(-bottom_v),
    }


def slice_normal(iop: tuple[float, float, float, float, float, float]) -> np.ndarray:
    """Return unit slice normal vector (row x col) in LPS coordinates."""
    r = np.asarray(iop[0:3], dtype=np.float64)
    c = np.asarray(iop[3:6], dtype=np.float64)
    n = np.cross(r, c)
    norm = float(np.linalg.norm(n))
    return n / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0])


def slice_position_along_normal(slice_data: SliceData) -> float:
    """Project IPP onto slice normal for reliable anatomical slice ordering."""
    if slice_data.image_position is not None and slice_data.image_orientation is not None:
        n = slice_normal(slice_data.image_orientation)
        return float(np.dot(np.asarray(slice_data.image_position, dtype=np.float64), n))
    if slice_data.slice_location is not None:
        return float(slice_data.slice_location)
    return float(slice_data.instance_number)


def format_slice_location(slice_data: SliceData) -> str:
    """Format slice location cleanly (e.g. 'H8.6' or 'F12.4' or 'R5.2')."""
    if slice_data.image_position is not None and slice_data.image_orientation is not None:
        n = slice_normal(slice_data.image_orientation)
        dom = int(np.argmax(np.abs(n)))
        coord = float(slice_data.image_position[dom])
        letter = _POS_LABELS[dom] if coord >= 0 else _NEG_LABELS[dom]
        return f"{letter}{abs(coord):.1f}"
    if slice_data.slice_location is not None:
        loc = float(slice_data.slice_location)
        letter = "H" if loc >= 0 else "F"
        return f"{letter}{abs(loc):.1f}"
    return ""


def compute_dfov_cm(slice_data: SliceData, zoom: float = 1.0) -> tuple[float, float]:
    """Compute Displayed Field of View (width_cm, height_cm) at current zoom."""
    row_sp, col_sp = slice_data.pixel_spacing
    z = max(float(zoom), 0.05)
    fov_w_cm = (slice_data.cols * col_sp) / 10.0 / z
    fov_h_cm = (slice_data.rows * row_sp) / 10.0 / z
    return (fov_w_cm, fov_h_cm)


def pixel_to_patient(slice_data: SliceData, col: float, row: float) -> tuple[float, float, float] | None:
    """Map 2D image pixel coordinate (col=x, row=y) to 3D LPS patient coordinate (mm)."""
    if slice_data.image_position is None or slice_data.image_orientation is None:
        return None
    ipp = np.asarray(slice_data.image_position, dtype=np.float64)
    row_cos = np.asarray(slice_data.image_orientation[0:3], dtype=np.float64)
    col_cos = np.asarray(slice_data.image_orientation[3:6], dtype=np.float64)
    row_sp, col_sp = slice_data.pixel_spacing
    pt = ipp + (col * col_sp) * row_cos + (row * row_sp) * col_cos
    return (float(pt[0]), float(pt[1]), float(pt[2]))


def patient_to_pixel(slice_data: SliceData, point_lps: Sequence[float]) -> tuple[float, float, float] | None:
    """Project 3D LPS patient point (mm) into 2D slice pixel coords (col, row, signed_dist_mm)."""
    if slice_data.image_position is None or slice_data.image_orientation is None:
        return None
    ipp = np.asarray(slice_data.image_position, dtype=np.float64)
    row_cos = np.asarray(slice_data.image_orientation[0:3], dtype=np.float64)
    col_cos = np.asarray(slice_data.image_orientation[3:6], dtype=np.float64)
    n = slice_normal(slice_data.image_orientation)
    row_sp, col_sp = slice_data.pixel_spacing
    if row_sp <= 0 or col_sp <= 0:
        return None
    delta = np.asarray(point_lps, dtype=np.float64) - ipp
    col = float(np.dot(delta, row_cos) / col_sp)
    row = float(np.dot(delta, col_cos) / row_sp)
    dist = float(np.dot(delta, n))
    return (col, row, dist)


def compute_scout_line(
    target_slice: SliceData,
    source_slice: SliceData,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Compute the 2D intersection segment of `source_slice`'s finite rectangle on `target_slice`.

    Returns `((x1, y1), (x2, y2))` in `target_slice` pixel coordinates `(col, row)`, or None
    if the planes are nearly parallel or do not intersect within `source_slice`'s bounds.
    """
    if (
        target_slice.image_position is None
        or target_slice.image_orientation is None
        or source_slice.image_position is None
        or source_slice.image_orientation is None
    ):
        return None

    n_target = slice_normal(target_slice.image_orientation)
    n_source = slice_normal(source_slice.image_orientation)

    # Skip nearly parallel planes (< ~10 degrees apart)
    if abs(float(np.dot(n_target, n_source))) > math.cos(math.radians(10.0)):
        return None

    # Four corners of source_slice in 3D LPS coordinates
    corners_px = [
        (0.0, 0.0),
        (float(source_slice.cols - 1), 0.0),
        (float(source_slice.cols - 1), float(source_slice.rows - 1)),
        (0.0, float(source_slice.rows - 1)),
    ]
    corners_3d = []
    for c, r in corners_px:
        pt = pixel_to_patient(source_slice, c, r)
        if pt is None:
            return None
        corners_3d.append(np.asarray(pt, dtype=np.float64))

    p0_target = np.asarray(target_slice.image_position, dtype=np.float64)
    # Signed distance of each source corner to the target plane
    dists = [float(np.dot(pt - p0_target, n_target)) for pt in corners_3d]

    intersections_3d: list[np.ndarray] = []
    for i in range(4):
        j = (i + 1) % 4
        d1, d2 = dists[i], dists[j]
        if abs(d1) < 1e-6:
            intersections_3d.append(corners_3d[i])
        elif (d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0):
            t = d1 / (d1 - d2)
            intersections_3d.append(corners_3d[i] + t * (corners_3d[j] - corners_3d[i]))

    # Deduplicate close points
    unique_pts: list[np.ndarray] = []
    for pt in intersections_3d:
        if not any(float(np.linalg.norm(pt - u)) < 1e-3 for u in unique_pts):
            unique_pts.append(pt)

    if len(unique_pts) < 2:
        # Fallback: project infinite line clipped to target image box
        return _intersect_infinite_planes_on_target(target_slice, source_slice)

    p1 = patient_to_pixel(target_slice, unique_pts[0])
    p2 = patient_to_pixel(target_slice, unique_pts[1])
    if p1 is None or p2 is None:
        return None
    return ((p1[0], p1[1]), (p2[0], p2[1]))


def _intersect_infinite_planes_on_target(
    target_slice: SliceData,
    source_slice: SliceData,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Clip infinite plane-plane intersection line against target slice rectangle."""
    if (
        target_slice.image_position is None
        or target_slice.image_orientation is None
        or source_slice.image_position is None
        or source_slice.image_orientation is None
    ):
        return None

    n_src = slice_normal(source_slice.image_orientation)
    p_src = np.asarray(source_slice.image_position, dtype=np.float64)

    # Evaluate plane equation n_src . (P(col, row) - p_src) = 0 on target slice edges
    w = float(target_slice.cols - 1)
    h = float(target_slice.rows - 1)
    target_corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    vals = []
    for c, r in target_corners:
        pt = pixel_to_patient(target_slice, c, r)
        if pt is None:
            return None
        vals.append(float(np.dot(np.asarray(pt) - p_src, n_src)))

    hits: list[tuple[float, float]] = []
    for i in range(4):
        j = (i + 1) % 4
        v1, v2 = vals[i], vals[j]
        c1, r1 = target_corners[i]
        c2, r2 = target_corners[j]
        if abs(v1) < 1e-6:
            hits.append((c1, r1))
        elif (v1 > 0 and v2 < 0) or (v1 < 0 and v2 > 0):
            t = v1 / (v1 - v2)
            hits.append((c1 + t * (c2 - c1), r1 + t * (r2 - r1)))

    unique_hits: list[tuple[float, float]] = []
    for pt in hits:
        if not any(math.hypot(pt[0] - u[0], pt[1] - u[1]) < 1e-2 for u in unique_hits):
            unique_hits.append(pt)

    if len(unique_hits) < 2:
        return None
    return (unique_hits[0], unique_hits[1])
