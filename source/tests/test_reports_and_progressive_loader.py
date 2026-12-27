"""Tests for two-phase progressive DICOM loading, RECIST/profile analysis, and PDF/DOCX report templates."""

from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from neuroview.core.dicom_loader import decode_remaining_slices, load_dicom_headers
from neuroview.core.measurements import (
    MeasurementKind,
    MeasurementStore,
    extract_roi_values,
    sample_line_profile,
)
from neuroview.core.report_generator import (
    ReportConfig,
    ReportFigure,
    SliceNoteStore,
    collect_report_slice_candidates,
    generate_docx_report,
    generate_pdf_report,
)
from neuroview.core.sample_generator import generate_sample_philips_study


def _dummy_png_bytes(size: int = 128) -> bytes:
    arr = np.linspace(0, 255, size * size, dtype=np.uint8).reshape(size, size)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_two_phase_progressive_loader(tmp_path: Path) -> None:
    study_dir = generate_sample_philips_study(tmp_path / "prog_study")

    # Phase 1: fast header scan + middle slices only
    patients, warnings = load_dicom_headers([study_dir], decode_middle_slices=True)
    assert not warnings
    assert len(patients) == 1
    series_list = patients[0].studies[0].series_list
    assert len(series_list) == 3

    # Middle slices are already decoded; non-middle slices remain lazy until decoded or accessed
    stir = next(s for s in series_list if "STIR" in s.series_description)
    assert stir.middle_slice is not None and stir.middle_slice.is_pixel_loaded is True
    assert stir.slices[0].is_pixel_loaded is False

    # Accessing pixel_array on an unloaded slice transparently decodes it on demand
    first_arr = stir.slices[0].pixel_array
    assert stir.slices[0].is_pixel_loaded is True
    assert first_arr.shape == (256, 256)
    assert first_arr.dtype == np.float32

    # Phase 2: background stream decodes all remaining slices
    decoded = decode_remaining_slices(patients, priority_series_uid=stir.series_instance_uid)
    assert decoded > 0
    for ser in series_list:
        assert all(sl.is_pixel_loaded for sl in ser.slices)


def test_bidirectional_recist_and_intensity_profile(tmp_path: Path) -> None:
    study_dir = generate_sample_philips_study(tmp_path / "recist_study")
    patients, _ = load_dicom_headers([study_dir], decode_middle_slices=True)
    ser = patients[0].studies[0].series_list[0]
    sl = ser.middle_slice
    assert sl is not None

    store = MeasurementStore()
    m_bi = store.create(
        MeasurementKind.BIDIRECTIONAL,
        ser.series_instance_uid,
        ser.num_slices // 2,
        [(100.0, 100.0), (140.0, 100.0), (120.0, 90.0), (120.0, 110.0)],
        sl,
        label="Target Lesion",
    )
    # 40 px * 0.70 mm = 28.0 mm long axis; 20 px * 0.70 mm = 14.0 mm short axis
    assert math.isclose(m_bi.metrics["long_axis_mm"], 28.0, abs_tol=0.1)
    assert math.isclose(m_bi.metrics["short_axis_mm"], 14.0, abs_tol=0.1)
    assert "Target Lesion" in m_bi.summary_text

    dists, vals = sample_line_profile(sl, (80.0, 128.0), (180.0, 128.0), num_samples=64)
    assert dists.shape == (64,) and vals.shape == (64,)
    assert float(dists[-1]) > 50.0

    m_ell = store.create(
        MeasurementKind.ELLIPSE,
        ser.series_instance_uid,
        ser.num_slices // 2,
        [(100.0, 100.0), (140.0, 140.0)],
        sl,
    )
    roi_vals = extract_roi_values(m_ell, sl)
    assert roi_vals.size > 500


def test_pdf_and_docx_report_generation_all_sizes_and_grids(tmp_path: Path) -> None:
    study_dir = generate_sample_philips_study(tmp_path / "rep_study")
    patients, _ = load_dicom_headers([study_dir], decode_middle_slices=True)
    study = patients[0].studies[0]
    series_list = study.series_list
    stir = next(s for s in series_list if "STIR" in s.series_description)
    sl = stir.middle_slice
    assert sl is not None

    m_store = MeasurementStore()
    n_store = SliceNoteStore()
    m_store.create(
        MeasurementKind.LENGTH,
        stir.series_instance_uid,
        stir.num_slices // 2,
        [(80.0, 90.0), (140.0, 110.0)],
        sl,
        label="Diameter",
    )
    n_store.set_comment(
        stir.series_instance_uid,
        stir.num_slices // 2,
        "Well-circumscribed focal hyperintense lesion in left periventricular white matter.",
    )

    candidates = collect_report_slice_candidates(series_list, m_store, n_store)
    assert len(candidates) == 1
    assert candidates[0].included is True
    assert "periventricular" in candidates[0].comment

    png = _dummy_png_bytes()
    figs = [
        ReportFigure(
            series_number=stir.series_number,
            series_description=stir.series_description,
            slice_index=i,
            total_slices=stir.num_slices,
            location_text=f"H{i:.1f}",
            png_bytes=png,
            comment=f"Slice {i + 1} findings note.",
            measurements=["Length: 42.0 mm"],
            physics_caption="TR 2463 ms · TE 60.0 ms",
        )
        for i in range(4)
    ]

    for page_size, grid in (("A4", "1-up"), ("Letter", "2-up"), ("Legal", "4-up"), ("A4", "Auto")):
        cfg = ReportConfig(page_size=page_size, grid_layout=grid)  # type: ignore[arg-type]
        pdf_path = tmp_path / f"report_{page_size}_{grid}.pdf"
        docx_path = tmp_path / f"report_{page_size}_{grid}.docx"

        generate_pdf_report(pdf_path, cfg, study, series_list, figs, m_store.items)
        generate_docx_report(docx_path, cfg, study, series_list, figs, m_store.items)

        assert pdf_path.exists() and pdf_path.read_bytes().startswith(b"%PDF-")
        assert pdf_path.stat().st_size > 4000
        assert docx_path.exists() and zipfile.is_zipfile(docx_path)
        with zipfile.ZipFile(docx_path) as zf:
            xml = zf.read("word/document.xml").decode("utf-8")
            assert "Slice 1 findings note." in xml
            assert any(name.startswith("word/media/image") for name in zf.namelist())
