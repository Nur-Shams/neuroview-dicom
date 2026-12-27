"""Built-in ML detection & segmentation pipelines plus ONNX/PyTorch model adapter."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from neuroview.ml.base import BaseMLDetector, DetectionFinding, DetectionOutput


def _otsu_threshold(values: np.ndarray) -> float:
    """Fast 256-bin Otsu threshold."""
    if values.size < 16:
        return float(np.mean(values)) if values.size else 0.0
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo + 1e-6:
        return lo
    hist, edges = np.histogram(values, bins=256, range=(lo, hi))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return lo
    centers = 0.5 * (edges[:-1] + edges[1:])
    w_bg = np.cumsum(hist)
    w_fg = total - w_bg
    sum_total = float(np.dot(hist, centers))
    sum_bg = np.cumsum(hist * centers)

    valid = (w_bg > 0) & (w_fg > 0)
    if not np.any(valid):
        return lo
    mean_bg = np.zeros_like(w_bg)
    mean_fg = np.zeros_like(w_fg)
    mean_bg[valid] = sum_bg[valid] / w_bg[valid]
    mean_fg[valid] = (sum_total - sum_bg[valid]) / w_fg[valid]
    var_between = w_bg * w_fg * (mean_bg - mean_fg) ** 2
    idx = int(np.argmax(var_between))
    return float(centers[idx])


class HyperintenseLesionDetector(BaseMLDetector):
    """Statistical Z-score + morphological focal hyperintensity candidate detector (FLAIR/T2/STIR)."""

    id = "hyperintense_lesion"
    name = "Focal Hyperintensity Detector"
    description = (
        "Detects focal hyperintense candidate regions (e.g. FLAIR/T2/STIR lesions) using "
        "foreground extraction, Z-score standardization, and morphological shape filtering."
    )

    def detect_slice(
        self,
        image: np.ndarray,
        *,
        slice_index: int,
        series_uid: str,
        pixel_spacing: tuple[float, float] = (1.0, 1.0),
        sensitivity: float = 0.55,
    ) -> DetectionOutput:
        t0 = time.perf_counter()
        arr = image.astype(np.float32, copy=False)
        row_sp, col_sp = pixel_spacing
        px_area_mm2 = row_sp * col_sp

        # 1. Foreground (head/tissue) mask via Otsu + hole filling + border erosion
        otsu = _otsu_threshold(arr)
        fg = arr > max(otsu * 0.65, float(np.percentile(arr, 25.0)))
        fg = ndimage.binary_fill_holes(fg)
        fg = ndimage.binary_opening(fg, iterations=2)
        # Keep largest connected foreground region (anatomy)
        lbl_fg, n_fg = ndimage.label(fg)
        if n_fg > 0:
            sizes = ndimage.sum(fg, lbl_fg, range(1, n_fg + 1))
            fg = lbl_fg == (int(np.argmax(sizes)) + 1)

        # Erode slightly inward to ignore bright outer scalp/fat rim
        interior = ndimage.binary_erosion(fg, iterations=max(2, min(arr.shape) // 48))
        if int(interior.sum()) < 64:
            interior = fg

        out = DetectionOutput(
            detector_name=self.name,
            series_uid=series_uid,
            class_colors={1: (255, 70, 115)},
            notes="Screening aid only — not for standalone clinical diagnosis.",
        )

        if int(interior.sum()) < 32:
            out.runtime_ms = (time.perf_counter() - t0) * 1000.0
            return out

        # 2. Robust Z-score inside interior anatomy (median + MAD)
        vals = arr[interior]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        sigma = max(mad, float(np.std(vals)) * 0.5, 1e-3)
        z_map = (arr - med) / sigma

        # Higher sensitivity -> lower Z-threshold (sensitivity 0.0 -> z=3.6, 0.5 -> z=2.45, 1.0 -> z=1.5)
        sens = float(np.clip(sensitivity, 0.0, 1.0))
        z_thresh = 3.5 - 2.0 * sens

        cand = interior & (z_map >= z_thresh)
        cand = ndimage.binary_opening(cand, iterations=1)
        cand = ndimage.binary_closing(cand, iterations=1)

        labeled, num = ndimage.label(cand)
        mask_out = np.zeros(arr.shape, dtype=np.uint8)
        findings: list[DetectionFinding] = []

        # Filter candidates by plausible focal lesion size (approx 8 mm^2 to 1800 mm^2)
        min_px = max(6, int(round(6.0 / max(px_area_mm2, 0.01))))
        max_px = max(min_px + 20, int(round(1800.0 / max(px_area_mm2, 0.01))))

        finding_idx = 0
        for comp_id in range(1, num + 1):
            comp = labeled == comp_id
            count = int(comp.sum())
            if count < min_px or count > max_px:
                continue

            ys, xs = np.nonzero(comp)
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            h, w = (y1 - y0 + 1), (x1 - x0 + 1)
            # Filter extremely thin linear artifacts (e.g. narrow fissure / sulcus lines)
            aspect = max(h, w) / max(min(h, w), 1)
            if aspect > 4.5:
                continue

            peak_z = float(np.max(z_map[comp]))
            mean_z = float(np.mean(z_map[comp]))
            # Confidence calibrated smoothly from peak & mean Z-score
            conf = float(np.clip((mean_z - (z_thresh - 0.5)) / 3.0 + 0.35 * min(peak_z / 5.0, 1.0), 0.15, 0.99))

            finding_idx += 1
            mask_out[comp] = 1
            findings.append(
                DetectionFinding(
                    id=f"L{slice_index + 1}-{finding_idx}",
                    label=f"Hyperintense ROI #{finding_idx}",
                    confidence=conf,
                    slice_index=slice_index,
                    bbox=(x0, y0, x1, y1),
                    centroid=(float(xs.mean()), float(ys.mean())),
                    area_mm2=float(count * px_area_mm2),
                    mean_intensity=float(np.mean(arr[comp])),
                    max_intensity=float(np.max(arr[comp])),
                    color=(255, 70, 115),
                )
            )

        if np.any(mask_out):
            out.masks[slice_index] = mask_out
        out.findings = sorted(findings, key=lambda f: f.confidence, reverse=True)
        out.runtime_ms = (time.perf_counter() - t0) * 1000.0
        return out


class TissueMultiOtsuSegmenter(BaseMLDetector):
    """Multi-class anatomical tissue segmentation (Low / Mid / High signal tissue classes)."""

    id = "tissue_segmenter"
    name = "Multi-Class Tissue Segmenter"
    description = (
        "Segments foreground anatomy into 3 signal-intensity tissue classes (e.g., Dark/Fluid, "
        "Parenchyma/White Matter, Bright/Cortex-CSF) for quantitative analysis."
    )

    def detect_slice(
        self,
        image: np.ndarray,
        *,
        slice_index: int,
        series_uid: str,
        pixel_spacing: tuple[float, float] = (1.0, 1.0),
        sensitivity: float = 0.5,
    ) -> DetectionOutput:
        t0 = time.perf_counter()
        arr = image.astype(np.float32, copy=False)
        row_sp, col_sp = pixel_spacing
        px_area_mm2 = row_sp * col_sp

        t_bg = _otsu_threshold(arr) * 0.65
        fg = ndimage.binary_fill_holes(arr > t_bg)
        fg = ndimage.binary_opening(fg, iterations=1)

        mask = np.zeros(arr.shape, dtype=np.uint8)
        colors = {
            1: (66, 165, 245),   # Class 1: Low-signal tissue / dark CSF
            2: (102, 187, 106),  # Class 2: Mid-signal parenchyma
            3: (255, 193, 7),    # Class 3: High-signal cortex / bright fluid
        }
        names = {
            1: "Low-Signal Tissue",
            2: "Mid-Signal Tissue",
            3: "High-Signal Tissue",
        }
        findings: list[DetectionFinding] = []

        if int(fg.sum()) >= 64:
            fg_vals = arr[fg]
            # Adjust split points slightly via sensitivity slider
            shift = (float(np.clip(sensitivity, 0.0, 1.0)) - 0.5) * 16.0
            q1 = float(np.percentile(fg_vals, np.clip(30.0 - shift, 10.0, 48.0)))
            q2 = float(np.percentile(fg_vals, np.clip(72.0 - shift, 52.0, 92.0)))

            mask[fg & (arr < q1)] = 1
            mask[fg & (arr >= q1) & (arr < q2)] = 2
            mask[fg & (arr >= q2)] = 3

            for cls_id in (1, 2, 3):
                comp = mask == cls_id
                cnt = int(comp.sum())
                if cnt == 0:
                    continue
                ys, xs = np.nonzero(comp)
                findings.append(
                    DetectionFinding(
                        id=f"T{slice_index + 1}-C{cls_id}",
                        label=names[cls_id],
                        confidence=0.95,
                        slice_index=slice_index,
                        bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                        centroid=(float(xs.mean()), float(ys.mean())),
                        area_mm2=float(cnt * px_area_mm2),
                        mean_intensity=float(np.mean(arr[comp])),
                        max_intensity=float(np.max(arr[comp])),
                        color=colors[cls_id],
                    )
                )

        out = DetectionOutput(
            detector_name=self.name,
            series_uid=series_uid,
            masks={slice_index: mask} if np.any(mask) else {},
            class_colors=colors,
            findings=findings,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            notes="3-class intensity tissue segmentation.",
        )
        return out


class ONNXDetectorAdapter(BaseMLDetector):
    """Plug-and-play adapter for custom trained ONNX segmentation/detection models.

    Drop in any trained `.onnx` model (e.g., U-Net / nnU-Net / MONAI / YOLOv8-seg exported
    to ONNX) by setting `model_path`. Automatically uses `onnxruntime` if installed.
    """

    id = "onnx_custom"
    name = "Custom ONNX Model (Plug-in)"
    description = (
        "Load a custom .onnx deep-learning model (U-Net / MONAI / YOLO-seg) for MRI inference. "
        "Requires optional `onnxruntime` package and a selected .onnx file."
    )

    def __init__(self, model_path: str | Path | None = None, input_size: int = 256) -> None:
        self.model_path: Path | None = Path(model_path) if model_path else None
        self.input_size = input_size
        self._session = None

    def set_model_path(self, path: str | Path) -> None:
        self.model_path = Path(path)
        self._session = None

    def _ensure_session(self) -> tuple[object | None, str]:
        if self.model_path is None or not self.model_path.is_file():
            return (None, "No .onnx model file configured yet. Select a .onnx model in the ML panel.")
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError:
            return (None, "Optional package `onnxruntime` is not installed (pip install onnxruntime).")
        if self._session is None:
            self._session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        return (self._session, "")

    def detect_slice(
        self,
        image: np.ndarray,
        *,
        slice_index: int,
        series_uid: str,
        pixel_spacing: tuple[float, float] = (1.0, 1.0),
        sensitivity: float = 0.5,
    ) -> DetectionOutput:
        t0 = time.perf_counter()
        session, err = self._ensure_session()
        if session is None:
            return DetectionOutput(
                detector_name=self.name,
                series_uid=series_uid,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                notes=err,
            )

        # Standard Z-score normalized (1, 1, H, W) tensor preprocessing
        arr = image.astype(np.float32, copy=False)
        std = max(float(np.std(arr)), 1e-4)
        norm = (arr - float(np.mean(arr))) / std
        zoom_y = self.input_size / max(arr.shape[0], 1)
        zoom_x = self.input_size / max(arr.shape[1], 1)
        resized = ndimage.zoom(norm, (zoom_y, zoom_x), order=1).astype(np.float32)
        inp = resized[None, None, :, :]

        inp_name = session.get_inputs()[0].name  # type: ignore[attr-defined]
        raw_out = session.run(None, {inp_name: inp})[0]  # type: ignore[attr-defined]
        prob = np.squeeze(raw_out)
        if prob.ndim == 3:
            prob = prob[1] if prob.shape[0] > 1 else prob[0]
        # Sigmoid if logits
        if float(prob.min()) < 0.0 or float(prob.max()) > 1.0:
            prob = 1.0 / (1.0 + np.exp(-np.clip(prob, -20.0, 20.0)))

        prob_orig = ndimage.zoom(prob, (arr.shape[0] / prob.shape[0], arr.shape[1] / prob.shape[1]), order=1)
        thresh = float(np.clip(1.0 - sensitivity, 0.1, 0.9))
        binary = prob_orig >= thresh
        mask = binary.astype(np.uint8)
        labeled, num = ndimage.label(binary)
        row_sp, col_sp = pixel_spacing
        findings: list[DetectionFinding] = []
        for cid in range(1, num + 1):
            comp = labeled == cid
            ys, xs = np.nonzero(comp)
            findings.append(
                DetectionFinding(
                    id=f"ONNX-{slice_index + 1}-{cid}",
                    label=f"ONNX Detection #{cid}",
                    confidence=float(np.mean(prob_orig[comp])),
                    slice_index=slice_index,
                    bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                    centroid=(float(xs.mean()), float(ys.mean())),
                    area_mm2=float(int(comp.sum()) * row_sp * col_sp),
                    mean_intensity=float(np.mean(arr[comp])),
                    max_intensity=float(np.max(arr[comp])),
                    color=(0, 230, 118),
                )
            )
        return DetectionOutput(
            detector_name=f"ONNX: {self.model_path.name if self.model_path else 'Model'}",
            series_uid=series_uid,
            masks={slice_index: mask} if np.any(mask) else {},
            class_colors={1: (0, 230, 118)},
            findings=findings,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            notes=f"Inference completed with {self.model_path.name if self.model_path else 'ONNX'}.",
        )
