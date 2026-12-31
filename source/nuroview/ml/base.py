"""Abstract interfaces and structured result types for ML image processing and detection."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class DetectionFinding:
    """Single detected lesion, structure, or anomaly on a 2D slice (or 3D volume slice)."""

    id: str
    label: str
    confidence: float  # 0.0..1.0
    slice_index: int
    bbox: tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max) in pixel coords
    centroid: tuple[float, float]  # (col, row)
    area_mm2: float
    mean_intensity: float
    max_intensity: float
    color: tuple[int, int, int] = (255, 75, 110)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "slice_index": int(self.slice_index),
            "bbox": list(self.bbox),
            "centroid": [round(self.centroid[0], 2), round(self.centroid[1], 2)],
            "area_mm2": round(float(self.area_mm2), 2),
            "mean_intensity": round(float(self.mean_intensity), 2),
            "max_intensity": round(float(self.max_intensity), 2),
        }


@dataclass
class DetectionOutput:
    """Structured output returned by any BaseMLDetector."""

    detector_name: str
    series_uid: str
    # Map slice_index -> uint8 label mask (0=bg, 1..K=class/instance)
    masks: dict[int, np.ndarray] = field(default_factory=dict)
    # Map class_id -> (R, G, B) display color
    class_colors: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    findings: list[DetectionFinding] = field(default_factory=list)
    runtime_ms: float = 0.0
    notes: str = ""

    def export_json(self, path: str | Path | None = None) -> str:
        payload = {
            "detector_name": self.detector_name,
            "series_uid": self.series_uid,
            "runtime_ms": round(self.runtime_ms, 2),
            "notes": self.notes,
            "total_findings": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }
        text = json.dumps(payload, indent=2)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text


@dataclass(frozen=True)
class ProcessorParamSpec:
    """Metadata describing an adjustable parameter or threshold for an image processor."""

    key: str
    label: str
    min_val: float
    max_val: float
    default: float
    step: float = 0.1
    decimals: int = 2
    suffix: str = ""


class BaseMLProcessor(ABC):
    """Base interface for image preprocessing / enhancement filters (2D float32 -> 2D float32)."""

    id: str = "base_processor"
    name: str = "Base Processor"
    description: str = ""
    param_specs: tuple[ProcessorParamSpec, ...] = ()

    @abstractmethod
    def process(self, image: np.ndarray, **params: Any) -> np.ndarray:
        """Process a 2D float32 medical image and return a float32 image of identical shape."""


class BaseMLDetector(ABC):
    """Base interface for ML detection / segmentation models (PyTorch, ONNX, MONAI, or classical)."""

    id: str = "base_detector"
    name: str = "Base Detector"
    description: str = ""
    supports_3d: bool = True

    @abstractmethod
    def detect_slice(
        self,
        image: np.ndarray,
        *,
        slice_index: int,
        series_uid: str,
        pixel_spacing: tuple[float, float] = (1.0, 1.0),
        sensitivity: float = 0.5,
    ) -> DetectionOutput:
        """Run detection/segmentation on a single 2D slice."""

    def detect_volume(
        self,
        slices: list[np.ndarray],
        *,
        series_uid: str,
        pixel_spacing: tuple[float, float] = (1.0, 1.0),
        sensitivity: float = 0.5,
    ) -> DetectionOutput:
        """Default 3D volume runner aggregating slice-by-slice detections (override for true 3D models)."""
        combined = DetectionOutput(detector_name=self.name, series_uid=series_uid)
        for idx, img in enumerate(slices):
            res = self.detect_slice(
                img,
                slice_index=idx,
                series_uid=series_uid,
                pixel_spacing=pixel_spacing,
                sensitivity=sensitivity,
            )
            combined.masks.update(res.masks)
            combined.class_colors.update(res.class_colors)
            combined.findings.extend(res.findings)
            combined.runtime_ms += res.runtime_ms
            if res.notes and not combined.notes:
                combined.notes = res.notes
        return combined


class MLPipelineRegistry:
    """Central registry for pluggable ML processors and detectors (shared across Qt & future Web API)."""

    def __init__(self) -> None:
        self._processors: dict[str, BaseMLProcessor] = {}
        self._detectors: dict[str, BaseMLDetector] = {}

    def register_processor(self, proc: BaseMLProcessor) -> None:
        self._processors[proc.id] = proc

    def register_detector(self, det: BaseMLDetector) -> None:
        self._detectors[det.id] = det

    @property
    def processors(self) -> list[BaseMLProcessor]:
        return list(self._processors.values())

    @property
    def detectors(self) -> list[BaseMLDetector]:
        return list(self._detectors.values())

    def get_processor(self, proc_id: str) -> BaseMLProcessor | None:
        return self._processors.get(proc_id)

    def get_detector(self, det_id: str) -> BaseMLDetector | None:
        return self._detectors.get(det_id)

    def run_processors(
        self,
        image: np.ndarray,
        processor_ids: list[str],
        processor_params: dict[str, dict[str, Any]] | None = None,
    ) -> np.ndarray:
        out = image.astype(np.float32, copy=True)
        for pid in processor_ids:
            proc = self._processors.get(pid)
            if proc is not None:
                kwargs = processor_params.get(pid, {}) if processor_params else {}
                out = proc.process(out, **kwargs)
        return out
