"""Modular ML Image Processing & Detection Pipeline (headless, web & Qt compatible)."""

from neuroview.ml.base import (
    BaseMLDetector,
    BaseMLProcessor,
    DetectionFinding,
    DetectionOutput,
    MLPipelineRegistry,
    ProcessorParamSpec,
)
from neuroview.ml.detectors import (
    HyperintenseLesionDetector,
    ONNXDetectorAdapter,
    TissueMultiOtsuSegmenter,
)
from neuroview.ml.processors import (
    BiasFieldCorrector,
    CLAHEEnhancer,
    EdgeGradientHighlighter,
    EdgePreservingDenoiser,
    GammaContrastEnhancer,
    IntensityThresholdMaskProcessor,
    MorphologicalFilterProcessor,
    UnsharpEnhancer,
)


def create_default_registry() -> MLPipelineRegistry:
    """Create the default registry preloaded with industry-standard medical image processors and detectors."""
    reg = MLPipelineRegistry()
    reg.register_processor(BiasFieldCorrector())
    reg.register_processor(CLAHEEnhancer())
    reg.register_processor(EdgePreservingDenoiser())
    reg.register_processor(UnsharpEnhancer())
    reg.register_processor(GammaContrastEnhancer())
    reg.register_processor(IntensityThresholdMaskProcessor())
    reg.register_processor(EdgeGradientHighlighter())
    reg.register_processor(MorphologicalFilterProcessor())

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
    "ProcessorParamSpec",
    "BiasFieldCorrector",
    "CLAHEEnhancer",
    "EdgePreservingDenoiser",
    "UnsharpEnhancer",
    "GammaContrastEnhancer",
    "IntensityThresholdMaskProcessor",
    "EdgeGradientHighlighter",
    "MorphologicalFilterProcessor",
    "HyperintenseLesionDetector",
    "TissueMultiOtsuSegmenter",
    "ONNXDetectorAdapter",
    "create_default_registry",
]
