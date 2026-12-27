"""Modular ML Image Processing & Detection Pipeline (headless, web & Qt compatible)."""

from neuroview.ml.base import (
    BaseMLDetector,
    BaseMLProcessor,
    DetectionFinding,
    DetectionOutput,
    MLPipelineRegistry,
)
from neuroview.ml.detectors import (
    HyperintenseLesionDetector,
    ONNXDetectorAdapter,
    TissueMultiOtsuSegmenter,
)
from neuroview.ml.processors import (
    BiasFieldCorrector,
    CLAHEEnhancer,
    EdgePreservingDenoiser,
    UnsharpEnhancer,
)


def create_default_registry() -> MLPipelineRegistry:
    """Create the default registry preloaded with built-in MRI processors and detectors."""
    reg = MLPipelineRegistry()
    reg.register_processor(BiasFieldCorrector())
    reg.register_processor(CLAHEEnhancer())
    reg.register_processor(EdgePreservingDenoiser())
    reg.register_processor(UnsharpEnhancer())

    reg.register_detector(HyperintenseLesionDetector())
    reg.register_detector(TissueMultiOtsuSegmenter())
    reg.register_detector(ONNXDetectorAdapter())
    return reg


__all__ = [
    "BaseMLProcessor",
    "BaseMLDetector",
    "DetectionFinding",
    "DetectionOutput",
    "MLPipelineRegistry",
    "BiasFieldCorrector",
    "CLAHEEnhancer",
    "EdgePreservingDenoiser",
    "UnsharpEnhancer",
    "HyperintenseLesionDetector",
    "TissueMultiOtsuSegmenter",
    "ONNXDetectorAdapter",
    "create_default_registry",
]
