"""Core headless medical imaging engine (zero Qt dependencies for future web reuse)."""

from nuroview.core.models import (
    DicomTagEntry,
    PatientRecord,
    SeriesData,
    SliceData,
    StudyRecord,
)
from nuroview.core.geometry import (
    compute_dfov_cm,
    compute_orientation_labels,
    compute_scout_line,
    pixel_to_patient,
    patient_to_pixel,
)
from nuroview.core.windowing import (
    COLORMAPS,
    WL_PRESETS,
    WindowPreset,
    apply_colormap,
    apply_window_level,
    compute_auto_window,
)

__all__ = [
    "DicomTagEntry",
    "PatientRecord",
    "StudyRecord",
    "SeriesData",
    "SliceData",
    "compute_dfov_cm",
    "compute_orientation_labels",
    "compute_scout_line",
    "pixel_to_patient",
    "patient_to_pixel",
    "COLORMAPS",
    "WL_PRESETS",
    "WindowPreset",
    "apply_colormap",
    "apply_window_level",
    "compute_auto_window",
]
