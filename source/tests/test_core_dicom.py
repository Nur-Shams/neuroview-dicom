"""Tests for classic & Philips Enhanced MR DICOM loading, scaling, and corrupt-file resilience."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import EnhancedMRImageStorage, ExplicitVRLittleEndian, generate_uid

from neuroview.core.dicom_loader import load_dicom_paths
from neuroview.core.sample_generator import generate_sample_philips_study


def test_load_generated_philips_study(tmp_path: Path) -> None:
    study_dir = generate_sample_philips_study(tmp_path / "philips_demo")
    patients, warnings = load_dicom_paths([study_dir])
    assert not warnings
    assert len(patients) == 1
    pat = patients[0]
    assert pat.patient_id == "NV-2026-001"
    assert len(pat.studies) == 1
    study = pat.studies[0]
    assert len(study.series_list) == 3

    # Verify Philips private tags & MRI physics metadata parsed accurately
    stir = next(s for s in study.series_list if "eeSTIR" in s.series_description)
    assert stir.num_slices == 24
    sl = stir.slices[0]
    assert sl.repetition_time is not None and abs(sl.repetition_time - 2463.10) < 0.1
    assert sl.echo_time == 60.0
    assert sl.echo_train_length == 17
    assert sl.magnetic_field_strength == "3T"
    assert sl.philips_scale_slope == 1.0
    assert any(t.is_private and t.tag == "(2005,100E)" for t in sl.tags)


def test_load_philips_enhanced_multiframe_mr(tmp_path: Path) -> None:
    """Verify Philips Enhanced MR multi-frame DICOM decoding with PerFrameFunctionalGroupsSequence."""
    fp = tmp_path / "philips_enhanced_mr.dcm"
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = EnhancedMRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(fp), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = EnhancedMRImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.PatientID = "PH-MF-01"
    ds.PatientName = "DOE^JANE"
    ds.Modality = "MR"
    ds.Manufacturer = "Philips Medical Systems"
    ds.SeriesNumber = 5
    ds.SeriesDescription = "Enhanced_MR_Multiframe"
    ds.NumberOfFrames = 6
    ds.Rows = 64
    ds.Columns = 64
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0

    frames = np.arange(6 * 64 * 64, dtype=np.uint16).reshape(6, 64, 64) % 2000
    ds.PixelData = frames.tobytes()

    # Shared & Per-Frame functional groups
    shared = Dataset()
    pm = Dataset()
    pm.PixelSpacing = ["0.5", "0.5"]
    pm.SliceThickness = "2.0"
    shared.PixelMeasuresSequence = Sequence([pm])
    po = Dataset()
    po.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
    shared.PlaneOrientationSequence = Sequence([po])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])

    per_frames = []
    for i in range(6):
        fg = Dataset()
        pp = Dataset()
        pp.ImagePositionPatient = ["-16.0", "-16.0", f"{i * 2.0:.1f}"]
        fg.PlanePositionSequence = Sequence([pp])
        pvt = Dataset()
        pvt.RescaleSlope = "2.0"
        pvt.RescaleIntercept = "-10.0"
        fg.PixelValueTransformationSequence = Sequence([pvt])
        per_frames.append(fg)
    ds.PerFrameFunctionalGroupsSequence = Sequence(per_frames)
    ds.save_as(str(fp), enforce_file_format=True)

    patients, warnings = load_dicom_paths([fp])
    assert not warnings
    assert len(patients) == 1
    ser = patients[0].studies[0].series_list[0]
    assert ser.is_enhanced_multiframe is True
    assert ser.num_slices == 6
    assert ser.slices[0].pixel_spacing == (0.5, 0.5)
    assert ser.slices[3].image_position == (-16.0, -16.0, 6.0)
    # Verify RescaleSlope/Intercept applied
    assert np.isclose(ser.slices[0].pixel_array[0, 0], frames[0, 0, 0] * 2.0 - 10.0)


def test_corrupt_files_never_crash_loader(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.dcm"
    bad.write_bytes(b"NOT A REAL DICOM FILE 1234567890")
    patients, warnings = load_dicom_paths([tmp_path])
    assert patients == []
    assert isinstance(warnings, list)
