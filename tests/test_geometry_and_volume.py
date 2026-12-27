"""Tests for 3D LPS geometry, oblique orientation labels, localizer scout lines, MPR & 3D rendering."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from neuroview.core.dicom_loader import load_dicom_paths
from neuroview.core.geometry import (
    compute_dfov_cm,
    compute_orientation_labels,
    compute_scout_line,
    patient_to_pixel,
    pixel_to_patient,
)
from neuroview.core.sample_generator import generate_sample_philips_study
from neuroview.core.volume import VolumeRaycaster3D, build_volume_from_series


def test_oblique_orientation_labels_and_rotation() -> None:
    # Pure axial: row=+L, col=+P -> left=R, right=L, top=A, bottom=P
    lbl = compute_orientation_labels((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    assert lbl == {"left": "R", "right": "L", "top": "A", "bottom": "P"}

    # 90 deg CW rotation: old top (A) -> right, old right (L) -> bottom
    lbl_90 = compute_orientation_labels((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), rotation_deg=90)
    assert lbl_90 == {"right": "A", "left": "P", "bottom": "L", "top": "R"}

    # Oblique axial (24 deg like Philips Ingenia reference image): RA / LP / AL / PR
    ang = math.radians(24.0)
    c, s = math.cos(ang), math.sin(ang)
    lbl_ob = compute_orientation_labels((c, s, 0.0, -s, c, 0.0))
    assert lbl_ob["right"] == "LP"
    assert lbl_ob["left"] == "RA"
    assert lbl_ob["top"] == "AL"
    assert lbl_ob["bottom"] == "PR"


def test_scout_line_and_3d_volume_mpr(tmp_path: Path) -> None:
    study_dir = generate_sample_philips_study(tmp_path / "study")
    patients, _ = load_dicom_paths([study_dir])
    series_list = patients[0].studies[0].series_list
    ax_ser = next(s for s in series_list if "eeSTIR" in s.series_description)
    sag_ser = next(s for s in series_list if "SAG" in s.series_description)

    # Round-trip pixel <-> patient coordinates
    sl = ax_ser.middle_slice
    assert sl is not None
    pt3d = pixel_to_patient(sl, 128.0, 128.0)
    assert pt3d is not None
    back = patient_to_pixel(sl, pt3d)
    assert back is not None
    assert math.isclose(back[0], 128.0, abs_tol=1e-3)
    assert math.isclose(back[1], 128.0, abs_tol=1e-3)
    assert abs(back[2]) < 1e-3

    # DFOV check (~17.9 x 17.9 cm at 256 * 0.70 mm)
    fw, fh = compute_dfov_cm(sl, zoom=1.0)
    assert math.isclose(fw, 17.92, abs_tol=0.1)
    assert math.isclose(fh, 17.92, abs_tol=0.1)

    # Localizer scout line between Axial and Sagittal slices
    sag_sl = sag_ser.middle_slice
    assert sag_sl is not None
    seg = compute_scout_line(sl, sag_sl)
    assert seg is not None
    (x1, y1), (x2, y2) = seg
    assert math.hypot(x2 - x1, y2 - y1) > 20.0

    # 3D Volume, Orthogonal MPR + Slabs, and 3D Raycaster modes
    vol = build_volume_from_series(ax_ser)
    assert vol is not None
    assert vol.shape == (24, 256, 256)
    for plane in ("axial", "coronal", "sagittal"):
        img, sp = vol.extract_mpr_slice(plane, 10, slab_thickness=3, slab_mode="MIP")
        assert img.ndim == 2 and img.dtype == np.float32
        assert sp[0] > 0 and sp[1] > 0

    raycaster = VolumeRaycaster3D(vol, max_dim=64)
    for mode in VolumeRaycaster3D.RENDER_MODES:
        rendered = raycaster.render(azimuth_deg=-30, elevation_deg=20, mode=mode, output_size=96)
        assert rendered.ndim == 2
        assert float(rendered.min()) >= 0.0 and float(rendered.max()) <= 1.0
