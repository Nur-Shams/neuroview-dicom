"""Core data structures for DICOM studies, series, slices, and metadata."""

from __future__ import annotations

import threading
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
    """Represents a single 2D DICOM image frame with full spatial & clinical metadata.

    Supports both eager `pixel_array` construction and two-phase progressive / lazy
    pixel decoding via `_pixel_loader` with thread-safe caching.
    """

    sop_instance_uid: str
    file_path: str
    frame_index: int  # 0 for classic single-frame; 0..N-1 for Philips Enhanced MR multi-frame
    instance_number: int
    pixel_array: np.ndarray | None = None  # 2D float32 calibrated/scaled pixel data (rows, cols)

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

    # Optional known dimensions before pixels are decoded
    _rows_hint: int = field(default=0, repr=False)
    _cols_hint: int = field(default=0, repr=False)

    # Lazy pixel & tag loaders (thread-safe for Phase-2 progressive decoding)
    _pixel_loader: Any = field(default=None, repr=False)
    _pixel_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _tags: list[DicomTagEntry] | None = field(default=None, repr=False)
    _tags_loader: Any = field(default=None, repr=False)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not hasattr(self, "_pixel_data"):
            self._pixel_data: np.ndarray | None = None

    @property
    def is_pixel_loaded(self) -> bool:
        return self._pixel_data is not None

    def ensure_pixels_loaded(self) -> np.ndarray:
        """Return float32 pixel array, decoding lazily on demand if Phase-2 hasn't reached this slice yet."""
        if self._pixel_data is not None:
            return self._pixel_data
        with self._pixel_lock:
            if self._pixel_data is None:
                if callable(self._pixel_loader):
                    arr = self._pixel_loader()
                    self._pixel_data = arr
                    self._rows_hint = int(arr.shape[0])
                    self._cols_hint = int(arr.shape[1])
                else:
                    h = max(self._rows_hint, 1)
                    w = max(self._cols_hint, 1)
                    self._pixel_data = np.zeros((h, w), dtype=np.float32)
        return self._pixel_data

    @property  # type: ignore[no-redef]
    def pixel_array(self) -> np.ndarray:
        return self.ensure_pixels_loaded()

    @pixel_array.setter
    def pixel_array(self, value: np.ndarray | None) -> None:
        if isinstance(value, property):
            value = None
        lock = self.__dict__.get("_pixel_lock")
        if lock is not None:
            with lock:
                self._pixel_data = value
                if value is not None:
                    self._rows_hint = int(value.shape[0])
                    self._cols_hint = int(value.shape[1])
        else:
            self._pixel_data = value
            if value is not None:
                self._rows_hint = int(value.shape[0])
                self._cols_hint = int(value.shape[1])

    @property
    def tags(self) -> list[DicomTagEntry]:
        if self._tags is None:
            if callable(self._tags_loader):
                try:
                    self._tags = self._tags_loader()
                except Exception:
                    self._tags = []
            else:
                self._tags = []
        return self._tags

    @tags.setter
    def tags(self, value: list[DicomTagEntry]) -> None:
        self._tags = value

    @property
    def rows(self) -> int:
        if self._pixel_data is not None:
            return int(self._pixel_data.shape[0])
        if self._rows_hint > 0:
            return self._rows_hint
        return int(self.pixel_array.shape[0])

    @property
    def cols(self) -> int:
        if self._pixel_data is not None:
            return int(self._pixel_data.shape[1])
        if self._cols_hint > 0:
            return self._cols_hint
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
