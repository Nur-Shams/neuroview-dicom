"""Core data structures for DICOM studies, series, slices, and metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class DicomTagEntry:
    """Single flattened DICOM header entry (including private tags)."""

    tag: str
    vr: str
    keyword: str
    name: str
    value: str
    is_private: bool = False


@dataclass
class SliceData:
    """Represents a single 2D DICOM image frame with full spatial & clinical metadata."""

    sop_instance_uid: str
    file_path: str
    frame_index: int  # 0 for classic single-frame; 0..N-1 for Philips Enhanced MR multi-frame
    instance_number: int
    pixel_array: np.ndarray  # 2D float32 calibrated/scaled pixel data (rows, cols)

    # Spatial geometry (LPS patient coordinate system, mm)
    pixel_spacing: tuple[float, float] = (1.0, 1.0)  # (row_spacing_mm, col_spacing_mm)
    slice_thickness: float | None = None
    spacing_between_slices: float | None = None
    image_position: tuple[float, float, float] | None = None  # IPP (x, y, z)
    image_orientation: tuple[float, float, float, float, float, float] | None = None  # IOP (rx,ry,rz,cx,cy,cz)
    slice_location: float | None = None

    # Display windowing & scaling
    window_center: float | None = None
    window_width: float | None = None
    rescale_slope: float = 1.0
    rescale_intercept: float = 0.0
    philips_scale_slope: float | None = None
    philips_scale_intercept: float | None = None
    photometric_interpretation: str = "MONOCHROME2"

    # Clinical overlay metadata (matches Philips Ingenia / standard MR & CT overlays)
    patient_id: str = ""
    patient_name: str = ""
    patient_sex: str = ""
    patient_age: str = ""
    study_date: str = ""
    acquisition_time: str = ""
    accession_number: str = ""
    study_description: str = ""
    series_number: str = ""
    series_description: str = ""
    modality: str = "MR"
    manufacturer: str = ""
    manufacturer_model: str = ""
    station_name: str = ""
    institution_name: str = ""
    magnetic_field_strength: str = ""

    # MRI / CT physics metadata
    repetition_time: float | None = None  # TR (ms)
    echo_time: float | None = None  # TE (ms)
    echo_train_length: int | None = None  # ET
    flip_angle: float | None = None
    receive_coil_name: str = ""
    kvp: float | None = None
    exposure_mas: float | None = None

    # Full searchable tag list (lazy or pre-populated)
    tags: list[DicomTagEntry] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def rows(self) -> int:
        return int(self.pixel_array.shape[0])

    @property
    def cols(self) -> int:
        return int(self.pixel_array.shape[1])


@dataclass
class SeriesData:
    """Ordered collection of 2D slices belonging to one DICOM series."""

    series_instance_uid: str
    series_number: str
    series_description: str
    modality: str
    study_instance_uid: str
    slices: list[SliceData] = field(default_factory=list)
    is_enhanced_multiframe: bool = False
    _thumbnail: np.ndarray | None = field(default=None, repr=False)

    @property
    def num_slices(self) -> int:
        return len(self.slices)

    @property
    def middle_slice(self) -> SliceData | None:
        if not self.slices:
            return None
        return self.slices[len(self.slices) // 2]

    def get_slice(self, index: int) -> SliceData | None:
        if not self.slices:
            return None
        clamped = max(0, min(index, len(self.slices) - 1))
        return self.slices[clamped]

    @property
    def display_title(self) -> str:
        desc = self.series_description.strip() or f"Series {self.series_number or '?'}"
        return desc


@dataclass
class StudyRecord:
    """DICOM Study containing one or more Series."""

    study_instance_uid: str
    study_date: str
    study_description: str
    accession_number: str
    patient_id: str
    patient_name: str
    patient_sex: str = ""
    patient_age: str = ""
    institution_name: str = ""
    manufacturer_model: str = ""
    series_list: list[SeriesData] = field(default_factory=list)

    @property
    def total_images(self) -> int:
        return sum(s.num_slices for s in self.series_list)


@dataclass
class PatientRecord:
    """Patient node grouping one or more Studies."""

    patient_id: str
    patient_name: str
    patient_sex: str = ""
    patient_age: str = ""
    studies: list[StudyRecord] = field(default_factory=list)
