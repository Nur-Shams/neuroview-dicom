"""Tests for modular ML image processors and focal lesion / tissue detectors."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neuroview.core.dicom_loader import load_dicom_paths
from neuroview.core.sample_generator import generate_sample_philips_study
from neuroview.ml import create_default_registry


def test_ml_processors_and_detectors_on_philips_flair(tmp_path: Path) -> None:
    study_dir = generate_sample_philips_study(tmp_path / "study")
    patients, _ = load_dicom_paths([study_dir])
    flair = next(s for s in patients[0].studies[0].series_list if "FLAIR" in s.series_description)
    mid_idx = flair.num_slices // 2
    sl = flair.slices[mid_idx]

    reg = create_default_registry()

    # Test every preprocessing filter preserves shape, finite values, and float32
    for proc in reg.processors:
        out = proc.process(sl.pixel_array)
        assert out.shape == sl.pixel_array.shape
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))

    # Test chained preprocessing
    chained = reg.run_processors(sl.pixel_array, ["bias_field", "denoise", "clahe"])
    assert chained.shape == sl.pixel_array.shape

    # Test Focal Hyperintensity Detector finds the synthetic FLAIR lesions!
    lesion_det = reg.get_detector("hyperintense_lesion")
    assert lesion_det is not None
    res = lesion_det.detect_slice(
        sl.pixel_array,
        slice_index=mid_idx,
        series_uid=flair.series_instance_uid,
        pixel_spacing=sl.pixel_spacing,
        sensitivity=0.55,
    )
    assert len(res.findings) >= 1
    assert mid_idx in res.masks
    report_json = res.export_json(tmp_path / "ml_report.json")
    assert "Focal Hyperintensity Detector" in report_json

    # Test Multi-Class Tissue Segmenter
    tissue_det = reg.get_detector("tissue_segmenter")
    assert tissue_det is not None
    t_res = tissue_det.detect_slice(
        sl.pixel_array,
        slice_index=mid_idx,
        series_uid=flair.series_instance_uid,
        pixel_spacing=sl.pixel_spacing,
    )
    assert len(t_res.findings) == 3
    assert mid_idx in t_res.masks

    # Test ONNX adapter fails gracefully without crashing when no .onnx path is set
    onnx_det = reg.get_detector("onnx_custom")
    assert onnx_det is not None
    o_res = onnx_det.detect_slice(sl.pixel_array, slice_index=0, series_uid=flair.series_instance_uid)
    assert o_res.findings == []
    assert "onnx" in o_res.notes.lower()

    # Test every processor exposes parameter specs and honors custom parameter values
    for proc in reg.processors:
        assert len(proc.param_specs) >= 1
    custom = reg.run_processors(
        sl.pixel_array,
        ["bias_field", "clahe", "denoise", "sharpen"],
        processor_params={
            "bias_field": {"sigma": 16.0, "bg_percentile": 20.0},
            "clahe": {"strength": 0.75, "window_size": 19.0},
            "denoise": {"sigma_spatial": 1.8, "edge_percentile": 90.0},
            "sharpen": {"amount": 1.1, "sigma": 1.5},
        },
    )
    assert custom.shape == sl.pixel_array.shape
    assert np.all(np.isfinite(custom))

