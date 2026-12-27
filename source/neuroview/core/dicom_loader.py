"""Resilient DICOM loader supporting classic single-frame & Philips Enhanced MR multi-frame."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue
from pydicom.tag import Tag

from neuroview.core.geometry import slice_position_along_normal
from neuroview.core.models import (
    DicomTagEntry,
    PatientRecord,
    SeriesData,
    SliceData,
    StudyRecord,
)

logger = logging.getLogger(__name__)

# Known Philips private tag descriptions for the DICOM Tag Inspector
_PHILIPS_PRIVATE_NAMES: dict[tuple[int, int], str] = {
    (0x2001, 0x100A): "Philips Slice Number MR",
    (0x2001, 0x1018): "Philips Number of Slices MR",
    (0x2001, 0x1020): "Philips Scanning Technique",
    (0x2001, 0x1060): "Philips Number of Stacks",
    (0x2005, 0x100D): "Philips Scale Intercept (MR)",
    (0x2005, 0x100E): "Philips Scale Slope (MR)",
    (0x2005, 0x1011): "Philips Image Type",
    (0x2005, 0x1020): "Philips Receive Coil Name",
    (0x2005, 0x140A): "Philips Rescale Intercept (Original)",
    (0x2005, 0x140B): "Philips Rescale Slope (Original)",
    (0x2005, 0x140F): "Philips Per-Frame Sequence",
}


def _safe_str(ds: Dataset, keyword: str, default: str = "") -> str:
    try:
        val = getattr(ds, keyword, None)
        if val is None:
            return default
        return str(val).strip()
    except Exception:
        return default


def _safe_float(val: object, default: float | None = None) -> float | None:
    if val is None:
        return default
    try:
        if isinstance(val, (list, tuple, MultiValue)):
            if not val:
                return default
            return float(val[0])
        return float(val)  # type: ignore[arg-type]
    except Exception:
        return default


def _safe_int(val: object, default: int | None = None) -> int | None:
    f = _safe_float(val, None)
    return int(round(f)) if f is not None else default


def _safe_float_tuple(val: object, length: int) -> tuple[float, ...] | None:
    if val is None:
        return None
    try:
        if isinstance(val, (list, tuple, MultiValue)) and len(val) >= length:
            return tuple(float(val[i]) for i in range(length))
    except Exception:
        return None
    return None


def _format_dicom_date(raw: str) -> str:
    """Convert YYYYMMDD -> DD-Mon-YYYY (matches clinical MRI display)."""
    raw = raw.strip()
    if len(raw) == 8 and raw.isdigit():
        months = (
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        )
        y = raw[0:4]
        m = int(raw[4:6])
        d = raw[6:8]
        if 1 <= m <= 12:
            return f"{d}-{months[m - 1]}-{y}"
    return raw


def _format_dicom_time(raw: str) -> str:
    """Convert HHMMSS.ff -> HH:MM:SS.ff."""
    raw = raw.strip()
    if len(raw) >= 6 and raw[0:6].isdigit():
        hh, mm, ss = raw[0:2], raw[2:4], raw[4:6]
        frac = raw[6:]
        return f"{hh}:{mm}:{ss}{frac}"
    return raw


def _format_person_name(raw: str) -> str:
    """Convert DICOM PN caret format 'LAST^FIRST^MID' -> 'LAST, FIRST MID' or readable string."""
    raw = raw.strip()
    if not raw:
        return "ANONYMOUS"
    if "^" in raw:
        parts = [p.strip() for p in raw.split("^") if p.strip()]
        return " ".join(parts)
    return raw


def extract_dicom_tags(ds: Dataset, max_value_len: int = 200) -> list[DicomTagEntry]:
    """Extract a flat, searchable list of DICOM tags including Philips private tags."""
    entries: list[DicomTagEntry] = []
    for elem in ds:
        if elem.tag == Tag(0x7FE0, 0x0010):  # Skip raw PixelData bytes
            entries.append(
                DicomTagEntry(
                    tag="(7FE0,0010)",
                    vr=str(elem.VR),
                    keyword="PixelData",
                    name="Pixel Data",
                    value=f"<binary {len(elem.value) if elem.value else 0} bytes>",
                    is_private=False,
                )
            )
            continue

        group, element = elem.tag.group, elem.tag.element
        is_priv = bool(elem.tag.is_private)
        tag_str = f"({group:04X},{element:04X})"
        keyword = elem.keyword or ""
        name = _PHILIPS_PRIVATE_NAMES.get((group, element), elem.name or keyword or "Private Tag")

        if elem.VR == "SQ":
            val_str = f"<Sequence: {len(elem.value)} item(s)>"
        elif elem.VR in ("OB", "OW", "OF", "OD", "UN"):
            n_bytes = len(elem.value) if isinstance(elem.value, (bytes, bytearray)) else 0
            val_str = f"<Binary {n_bytes} bytes>"
        else:
            try:
                val_str = str(elem.value)
            except Exception:
                val_str = "<unreadable>"
            if len(val_str) > max_value_len:
                val_str = val_str[:max_value_len] + "…"

        entries.append(
            DicomTagEntry(
                tag=tag_str,
                vr=str(elem.VR),
                keyword=keyword,
                name=name,
                value=val_str,
                is_private=is_priv,
            )
        )
    return entries


def _extract_philips_private_scaling(
    ds: Dataset,
    frame_item: Dataset | None = None,
) -> tuple[float | None, float | None]:
    """Read Philips MR private ScaleSlope (2005,100E) and ScaleIntercept (2005,100D)."""
    sources: list[Dataset] = []
    if frame_item is not None:
        sources.append(frame_item)
        priv_seq = frame_item.get(Tag(0x2005, 0x140F))
        if priv_seq and len(priv_seq.value) > 0:
            sources.append(priv_seq.value[0])
    sources.append(ds)

    ss: float | None = None
    si: float | None = None
    for src in sources:
        if ss is None and Tag(0x2005, 0x100E) in src:
            ss = _safe_float(src[Tag(0x2005, 0x100E)].value)
        if si is None and Tag(0x2005, 0x100D) in src:
            si = _safe_float(src[Tag(0x2005, 0x100D)].value)
    return (ss, si)


def _get_fg_attr(
    frame_fg: Dataset | None,
    shared_fg: Dataset | None,
    seq_name: str,
    attr_name: str,
) -> object:
    """Safely read an attribute from PerFrameFunctionalGroupsSequence or SharedFunctionalGroupsSequence."""
    for fg in (frame_fg, shared_fg):
        if fg is None:
            continue
        seq = getattr(fg, seq_name, None)
        if seq and len(seq) > 0:
            val = getattr(seq[0], attr_name, None)
            if val is not None:
                return val
    return None


def _apply_pixel_scaling(
    raw_frame: np.ndarray,
    slope: float,
    intercept: float,
    photometric: str,
) -> np.ndarray:
    """Convert raw DICOM pixel frame to calibrated float32 2D array."""
    raw = np.asarray(raw_frame)
    was_integer = np.issubdtype(raw.dtype, np.integer)

    # Handle RGB / multi-channel secondary capture gracefully -> luminance float32
    if raw.ndim == 3 and raw.shape[-1] in (3, 4):
        arr = (
            np.float32(0.299) * raw[..., 0].astype(np.float32)
            + np.float32(0.587) * raw[..., 1].astype(np.float32)
            + np.float32(0.114) * raw[..., 2].astype(np.float32)
        )
    elif raw.dtype == np.float32:
        arr = raw.copy()
    else:
        arr = raw.astype(np.float32, copy=False)

    if slope != 1.0 or intercept != 0.0:
        arr *= np.float32(slope)
        if intercept != 0.0:
            arr += np.float32(intercept)

    # Note: MONOCHROME1 (bright = low value) is normalized so higher value = brighter in default display
    if photometric.upper() == "MONOCHROME1":
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        arr = (np.float32(hi + lo)) - arr

    # Integer DICOM inputs cannot contain NaN/Inf; only scan float inputs defensively
    if not was_integer and not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _make_lazy_tags_loader(file_path: str) -> Callable[[], list[DicomTagEntry]]:
    """Create a cached lazy tag loader that reads only DICOM headers on first access."""
    cached: list[list[DicomTagEntry]] = []

    def _load() -> list[DicomTagEntry]:
        if not cached:
            ds_hdr = pydicom.dcmread(file_path, stop_before_pixels=True, force=True)
            cached.append(extract_dicom_tags(ds_hdr))
        return cached[0]

    return _load


def _build_slices_from_dataset(ds: Dataset, file_path: str) -> list[SliceData]:
    """Decode a pydicom Dataset into one or more SliceData objects (handles Philips Enhanced MR)."""
    if "PixelData" not in ds:
        return []

    try:
        pixel_data = ds.pixel_array
    except Exception as exc:
        logger.warning("Failed to decode pixel_array in %s: %s", file_path, exc)
        return []

    photometric = _safe_str(ds, "PhotometricInterpretation", "MONOCHROME2")
    num_frames = _safe_int(getattr(ds, "NumberOfFrames", None), 1) or 1

    # Normalize pixel_data into list of 2D frames
    frames: list[np.ndarray] = []
    if num_frames > 1 and pixel_data.ndim >= 3:
        # Multi-frame (e.g., Philips Enhanced MR Image Storage)
        if pixel_data.ndim == 3 and pixel_data.shape[-1] in (3, 4) and pixel_data.shape[0] != num_frames:
            frames = [pixel_data]
        else:
            for i in range(min(num_frames, pixel_data.shape[0])):
                frames.append(pixel_data[i])
    else:
        frames = [pixel_data]

    shared_fg_seq = getattr(ds, "SharedFunctionalGroupsSequence", None)
    shared_fg = shared_fg_seq[0] if shared_fg_seq and len(shared_fg_seq) > 0 else None
    per_frame_seq = getattr(ds, "PerFrameFunctionalGroupsSequence", None)

    tags_loader = _make_lazy_tags_loader(file_path)

    # Shared clinical metadata
    patient_id = _safe_str(ds, "PatientID", "UNKNOWN")
    patient_name = _format_person_name(_safe_str(ds, "PatientName", "ANONYMOUS"))
    patient_sex = _safe_str(ds, "PatientSex", "")
    patient_age = _safe_str(ds, "PatientAge", "")
    study_date = _format_dicom_date(_safe_str(ds, "StudyDate", ""))
    acq_time = _format_dicom_time(
        _safe_str(ds, "AcquisitionTime", "") or _safe_str(ds, "ContentTime", "")
    )
    accession = _safe_str(ds, "AccessionNumber", "")
    study_desc = _safe_str(ds, "StudyDescription", "Unnamed Study")
    series_num = _safe_str(ds, "SeriesNumber", "1")
    series_desc = _safe_str(ds, "SeriesDescription", "") or _safe_str(ds, "ProtocolName", "") or f"Series {series_num}"
    modality = _safe_str(ds, "Modality", "MR")
    manufacturer = _safe_str(ds, "Manufacturer", "")
    model_name = _safe_str(ds, "ManufacturerModelName", "")
    station_name = _safe_str(ds, "StationName", "")
    institution = _safe_str(ds, "InstitutionName", "")

    mag_val = _safe_float(getattr(ds, "MagneticFieldStrength", None))
    mag_str = f"{mag_val:g}T" if mag_val is not None else ""

    # MR coil name (standard or Philips private 2005,1020)
    coil_name = _safe_str(ds, "ReceiveCoilName", "")
    if not coil_name and Tag(0x2005, 0x1020) in ds:
        coil_name = str(ds[Tag(0x2005, 0x1020)].value).strip()
    if not coil_name and shared_fg is not None:
        coil_val = _get_fg_attr(None, shared_fg, "MRReceiveCoilSequence", "ReceiveCoilName")
        if coil_val is not None:
            coil_name = str(coil_val).strip()

    base_tr = _safe_float(getattr(ds, "RepetitionTime", None))
    base_te = _safe_float(getattr(ds, "EchoTime", None))
    base_et = _safe_int(getattr(ds, "EchoTrainLength", None))
    base_fa = _safe_float(getattr(ds, "FlipAngle", None))
    base_kvp = _safe_float(getattr(ds, "KVP", None))
    base_mas = _safe_float(getattr(ds, "Exposure", None))
    sop_uid = _safe_str(ds, "SOPInstanceUID", file_path)
    base_inst = _safe_int(getattr(ds, "InstanceNumber", None), 1) or 1

    slices: list[SliceData] = []
    for idx, raw_frame in enumerate(frames):
        frame_fg = per_frame_seq[idx] if (per_frame_seq and idx < len(per_frame_seq)) else None

        # Pixel Spacing
        ps_raw = _get_fg_attr(frame_fg, shared_fg, "PixelMeasuresSequence", "PixelSpacing")
        if ps_raw is None:
            ps_raw = getattr(ds, "PixelSpacing", None) or getattr(ds, "ImagerPixelSpacing", None)
        ps = _safe_float_tuple(ps_raw, 2) or (1.0, 1.0)
        pixel_spacing = (max(ps[0], 1e-4), max(ps[1], 1e-4))

        # Slice Thickness & Spacing Between Slices
        st_raw = _get_fg_attr(frame_fg, shared_fg, "PixelMeasuresSequence", "SliceThickness")
        slice_thickness = _safe_float(st_raw if st_raw is not None else getattr(ds, "SliceThickness", None))
        sbs_raw = _get_fg_attr(frame_fg, shared_fg, "PixelMeasuresSequence", "SpacingBetweenSlices")
        spacing_between = _safe_float(sbs_raw if sbs_raw is not None else getattr(ds, "SpacingBetweenSlices", None))

        # IPP & IOP
        ipp_raw = _get_fg_attr(frame_fg, shared_fg, "PlanePositionSequence", "ImagePositionPatient")
        if ipp_raw is None:
            ipp_raw = getattr(ds, "ImagePositionPatient", None)
        ipp = _safe_float_tuple(ipp_raw, 3)

        iop_raw = _get_fg_attr(frame_fg, shared_fg, "PlaneOrientationSequence", "ImageOrientationPatient")
        if iop_raw is None:
            iop_raw = getattr(ds, "ImageOrientationPatient", None)
        iop = _safe_float_tuple(iop_raw, 6)

        slice_loc = _safe_float(getattr(ds, "SliceLocation", None))

        # Window / Level
        wc_raw = _get_fg_attr(frame_fg, shared_fg, "FrameVOILUTSequence", "WindowCenter")
        ww_raw = _get_fg_attr(frame_fg, shared_fg, "FrameVOILUTSequence", "WindowWidth")
        wc = _safe_float(wc_raw if wc_raw is not None else getattr(ds, "WindowCenter", None))
        ww = _safe_float(ww_raw if ww_raw is not None else getattr(ds, "WindowWidth", None))

        # Rescale Slope / Intercept + Philips private scaling
        rs_raw = _get_fg_attr(frame_fg, shared_fg, "PixelValueTransformationSequence", "RescaleSlope")
        ri_raw = _get_fg_attr(frame_fg, shared_fg, "PixelValueTransformationSequence", "RescaleIntercept")
        slope = _safe_float(rs_raw if rs_raw is not None else getattr(ds, "RescaleSlope", None), 1.0) or 1.0
        intercept = _safe_float(ri_raw if ri_raw is not None else getattr(ds, "RescaleIntercept", None), 0.0) or 0.0
        p_ss, p_si = _extract_philips_private_scaling(ds, frame_fg)

        # Frame-level TR/TE (Philips Enhanced MR stores TR/TE in MRTimingAndRelatedParametersSequence / MREchoSequence)
        tr = _safe_float(_get_fg_attr(frame_fg, shared_fg, "MRTimingAndRelatedParametersSequence", "RepetitionTime")) or base_tr
        te = _safe_float(_get_fg_attr(frame_fg, shared_fg, "MREchoSequence", "EffectiveEchoTime")) or base_te
        et = _safe_int(_get_fg_attr(frame_fg, shared_fg, "MRTimingAndRelatedParametersSequence", "EchoTrainLength")) or base_et

        scaled_arr = _apply_pixel_scaling(raw_frame, slope, intercept, photometric)

        slices.append(
            SliceData(
                sop_instance_uid=f"{sop_uid}#{idx}" if len(frames) > 1 else sop_uid,
                file_path=file_path,
                frame_index=idx,
                instance_number=idx + 1 if len(frames) > 1 else base_inst,
                pixel_array=scaled_arr,
                pixel_spacing=pixel_spacing,
                slice_thickness=slice_thickness,
                spacing_between_slices=spacing_between,
                image_position=ipp,  # type: ignore[arg-type]
                image_orientation=iop,  # type: ignore[arg-type]
                slice_location=slice_loc,
                window_center=wc,
                window_width=ww,
                rescale_slope=slope,
                rescale_intercept=intercept,
                philips_scale_slope=p_ss,
                philips_scale_intercept=p_si,
                photometric_interpretation=photometric,
                patient_id=patient_id,
                patient_name=patient_name,
                patient_sex=patient_sex,
                patient_age=patient_age,
                study_date=study_date,
                acquisition_time=acq_time,
                accession_number=accession,
                study_description=study_desc,
                series_number=series_num,
                series_description=series_desc,
                modality=modality,
                manufacturer=manufacturer,
                manufacturer_model=model_name,
                station_name=station_name,
                institution_name=institution,
                magnetic_field_strength=mag_str,
                repetition_time=tr,
                echo_time=te,
                echo_train_length=et,
                flip_angle=base_fa,
                receive_coil_name=coil_name,
                kvp=base_kvp,
                exposure_mas=base_mas,
                _tags_loader=tags_loader,
            )
        )

    return slices


def _is_likely_dicom_file(path: Path) -> bool:
    """Fast pre-filter checking DICM magic header or .dcm/.ima extension."""
    if not path.is_file():
        return False
    name_lower = path.name.lower()
    if name_lower == "dicomdir" or name_lower.startswith("."):
        return False
    if name_lower.endswith((".dcm", ".dicom", ".ima")):
        return True
    if name_lower.endswith((".png", ".jpg", ".jpeg", ".txt", ".json", ".xml", ".csv", ".pdf", ".py", ".md", ".exe", ".dll")):
        return False
    try:
        with path.open("rb") as fh:
            header = fh.read(132)
            if len(header) >= 132 and header[128:132] == b"DICM":
                return True
    except OSError:
        return False
    return False


def collect_dicom_files(paths: list[str | Path]) -> list[Path]:
    """Recursively collect candidate DICOM files from any mix of files and folders."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(p)
        elif p.is_dir():
            for root, _, filenames in os.walk(p):
                for fname in sorted(filenames):
                    fp = Path(root) / fname
                    if _is_likely_dicom_file(fp):
                        resolved = fp.resolve()
                        if resolved not in seen:
                            seen.add(resolved)
                            found.append(fp)
    return found


def _make_lazy_pixel_loader(
    file_path: str,
    frame_index: int,
    num_frames: int,
    slope: float,
    intercept: float,
    photometric: str,
    shared_frames_cache: dict[str, Any] | None = None,
) -> Callable[[], np.ndarray]:
    """Create a lazy pixel decoder for a single frame (reuses multi-frame decode if shared)."""

    def _decode() -> np.ndarray:
        if shared_frames_cache is not None:
            lock = shared_frames_cache["lock"]
            with lock:
                if "frames" not in shared_frames_cache:
                    ds_full = pydicom.dcmread(file_path, force=True)
                    pdata = ds_full.pixel_array
                    if num_frames > 1 and pdata.ndim >= 3 and not (
                        pdata.ndim == 3 and pdata.shape[-1] in (3, 4) and pdata.shape[0] != num_frames
                    ):
                        shared_frames_cache["frames"] = pdata
                    else:
                        shared_frames_cache["frames"] = [pdata]
                frames_obj = shared_frames_cache["frames"]
                raw_frame = frames_obj[frame_index] if frame_index < len(frames_obj) else frames_obj[0]
            return _apply_pixel_scaling(raw_frame, slope, intercept, photometric)

        ds_full = pydicom.dcmread(file_path, force=True)
        pdata = ds_full.pixel_array
        if num_frames > 1 and pdata.ndim >= 3 and not (
            pdata.ndim == 3 and pdata.shape[-1] in (3, 4) and pdata.shape[0] != num_frames
        ):
            raw_frame = pdata[frame_index]
        else:
            raw_frame = pdata
        return _apply_pixel_scaling(raw_frame, slope, intercept, photometric)

    return _decode


def _build_header_slices_from_dataset(ds: Dataset, file_path: str) -> list[SliceData]:
    """Build SliceData objects from a header-only DICOM Dataset (Phase 1 — zero pixel I/O)."""
    rows = _safe_int(getattr(ds, "Rows", None), 0) or 0
    cols = _safe_int(getattr(ds, "Columns", None), 0) or 0
    if rows <= 0 or cols <= 0:
        return []

    photometric = _safe_str(ds, "PhotometricInterpretation", "MONOCHROME2")
    num_frames = max(1, _safe_int(getattr(ds, "NumberOfFrames", None), 1) or 1)

    shared_fg_seq = getattr(ds, "SharedFunctionalGroupsSequence", None)
    shared_fg = shared_fg_seq[0] if shared_fg_seq and len(shared_fg_seq) > 0 else None
    per_frame_seq = getattr(ds, "PerFrameFunctionalGroupsSequence", None)

    tags_loader = _make_lazy_tags_loader(file_path)
    shared_cache: dict[str, Any] | None = (
        {"lock": __import__("threading").Lock()} if num_frames > 1 else None
    )

    patient_id = _safe_str(ds, "PatientID", "UNKNOWN")
    patient_name = _format_person_name(_safe_str(ds, "PatientName", "ANONYMOUS"))
    patient_sex = _safe_str(ds, "PatientSex", "")
    patient_age = _safe_str(ds, "PatientAge", "")
    study_date = _format_dicom_date(_safe_str(ds, "StudyDate", ""))
    acq_time = _format_dicom_time(
        _safe_str(ds, "AcquisitionTime", "") or _safe_str(ds, "ContentTime", "")
    )
    accession = _safe_str(ds, "AccessionNumber", "")
    study_desc = _safe_str(ds, "StudyDescription", "Unnamed Study")
    series_num = _safe_str(ds, "SeriesNumber", "1")
    series_desc = _safe_str(ds, "SeriesDescription", "") or _safe_str(ds, "ProtocolName", "") or f"Series {series_num}"
    modality = _safe_str(ds, "Modality", "MR")
    manufacturer = _safe_str(ds, "Manufacturer", "")
    model_name = _safe_str(ds, "ManufacturerModelName", "")
    station_name = _safe_str(ds, "StationName", "")
    institution = _safe_str(ds, "InstitutionName", "")

    mag_val = _safe_float(getattr(ds, "MagneticFieldStrength", None))
    mag_str = f"{mag_val:g}T" if mag_val is not None else ""

    coil_name = _safe_str(ds, "ReceiveCoilName", "")
    if not coil_name and Tag(0x2005, 0x1020) in ds:
        coil_name = str(ds[Tag(0x2005, 0x1020)].value).strip()
    if not coil_name and shared_fg is not None:
        coil_val = _get_fg_attr(None, shared_fg, "MRReceiveCoilSequence", "ReceiveCoilName")
        if coil_val is not None:
            coil_name = str(coil_val).strip()

    base_tr = _safe_float(getattr(ds, "RepetitionTime", None))
    base_te = _safe_float(getattr(ds, "EchoTime", None))
    base_et = _safe_int(getattr(ds, "EchoTrainLength", None))
    base_fa = _safe_float(getattr(ds, "FlipAngle", None))
    base_kvp = _safe_float(getattr(ds, "KVP", None))
    base_mas = _safe_float(getattr(ds, "Exposure", None))
    sop_uid = _safe_str(ds, "SOPInstanceUID", file_path)
    base_inst = _safe_int(getattr(ds, "InstanceNumber", None), 1) or 1

    slices: list[SliceData] = []
    for idx in range(num_frames):
        frame_fg = per_frame_seq[idx] if (per_frame_seq and idx < len(per_frame_seq)) else None

        ps_raw = _get_fg_attr(frame_fg, shared_fg, "PixelMeasuresSequence", "PixelSpacing")
        if ps_raw is None:
            ps_raw = getattr(ds, "PixelSpacing", None) or getattr(ds, "ImagerPixelSpacing", None)
        ps = _safe_float_tuple(ps_raw, 2) or (1.0, 1.0)
        pixel_spacing = (max(ps[0], 1e-4), max(ps[1], 1e-4))

        st_raw = _get_fg_attr(frame_fg, shared_fg, "PixelMeasuresSequence", "SliceThickness")
        slice_thickness = _safe_float(st_raw if st_raw is not None else getattr(ds, "SliceThickness", None))
        sbs_raw = _get_fg_attr(frame_fg, shared_fg, "PixelMeasuresSequence", "SpacingBetweenSlices")
        spacing_between = _safe_float(sbs_raw if sbs_raw is not None else getattr(ds, "SpacingBetweenSlices", None))

        ipp_raw = _get_fg_attr(frame_fg, shared_fg, "PlanePositionSequence", "ImagePositionPatient")
        if ipp_raw is None:
            ipp_raw = getattr(ds, "ImagePositionPatient", None)
        ipp = _safe_float_tuple(ipp_raw, 3)

        iop_raw = _get_fg_attr(frame_fg, shared_fg, "PlaneOrientationSequence", "ImageOrientationPatient")
        if iop_raw is None:
            iop_raw = getattr(ds, "ImageOrientationPatient", None)
        iop = _safe_float_tuple(iop_raw, 6)

        slice_loc = _safe_float(getattr(ds, "SliceLocation", None))

        wc_raw = _get_fg_attr(frame_fg, shared_fg, "FrameVOILUTSequence", "WindowCenter")
        ww_raw = _get_fg_attr(frame_fg, shared_fg, "FrameVOILUTSequence", "WindowWidth")
        wc = _safe_float(wc_raw if wc_raw is not None else getattr(ds, "WindowCenter", None))
        ww = _safe_float(ww_raw if ww_raw is not None else getattr(ds, "WindowWidth", None))

        rs_raw = _get_fg_attr(frame_fg, shared_fg, "PixelValueTransformationSequence", "RescaleSlope")
        ri_raw = _get_fg_attr(frame_fg, shared_fg, "PixelValueTransformationSequence", "RescaleIntercept")
        slope = _safe_float(rs_raw if rs_raw is not None else getattr(ds, "RescaleSlope", None), 1.0) or 1.0
        intercept = _safe_float(ri_raw if ri_raw is not None else getattr(ds, "RescaleIntercept", None), 0.0) or 0.0
        p_ss, p_si = _extract_philips_private_scaling(ds, frame_fg)

        tr = _safe_float(_get_fg_attr(frame_fg, shared_fg, "MRTimingAndRelatedParametersSequence", "RepetitionTime")) or base_tr
        te = _safe_float(_get_fg_attr(frame_fg, shared_fg, "MREchoSequence", "EffectiveEchoTime")) or base_te
        et = _safe_int(_get_fg_attr(frame_fg, shared_fg, "MRTimingAndRelatedParametersSequence", "EchoTrainLength")) or base_et

        px_loader = _make_lazy_pixel_loader(
            file_path, idx, num_frames, slope, intercept, photometric, shared_cache
        )

        slices.append(
            SliceData(
                sop_instance_uid=f"{sop_uid}#{idx}" if num_frames > 1 else sop_uid,
                file_path=file_path,
                frame_index=idx,
                instance_number=idx + 1 if num_frames > 1 else base_inst,
                pixel_array=None,
                pixel_spacing=pixel_spacing,
                slice_thickness=slice_thickness,
                spacing_between_slices=spacing_between,
                image_position=ipp,  # type: ignore[arg-type]
                image_orientation=iop,  # type: ignore[arg-type]
                slice_location=slice_loc,
                window_center=wc,
                window_width=ww,
                rescale_slope=slope,
                rescale_intercept=intercept,
                philips_scale_slope=p_ss,
                philips_scale_intercept=p_si,
                photometric_interpretation=photometric,
                patient_id=patient_id,
                patient_name=patient_name,
                patient_sex=patient_sex,
                patient_age=patient_age,
                study_date=study_date,
                acquisition_time=acq_time,
                accession_number=accession,
                study_description=study_desc,
                series_number=series_num,
                series_description=series_desc,
                modality=modality,
                manufacturer=manufacturer,
                manufacturer_model=model_name,
                station_name=station_name,
                institution_name=institution,
                magnetic_field_strength=mag_str,
                repetition_time=tr,
                echo_time=te,
                echo_train_length=et,
                flip_angle=base_fa,
                receive_coil_name=coil_name,
                kvp=base_kvp,
                exposure_mas=base_mas,
                _rows_hint=rows,
                _cols_hint=cols,
                _pixel_loader=px_loader,
                _tags_loader=tags_loader,
            )
        )
    return slices


def _load_single_dicom_file(
    fp: Path,
    header_only: bool = False,
) -> tuple[str | None, str | None, list[SliceData], str | None]:
    """Read a single DICOM file (either full pixels or Phase-1 header-only)."""
    try:
        ds = pydicom.dcmread(str(fp), stop_before_pixels=header_only, force=True)
    except Exception as exc:
        return (None, None, [], f"Skipped unreadable file {fp.name}: {exc}")

    if header_only:
        slices = _build_header_slices_from_dataset(ds, str(fp))
        if not slices:
            return (None, None, [], None)
    else:
        if "PixelData" not in ds:
            return (None, None, [], None)
        slices = _build_slices_from_dataset(ds, str(fp))
        if not slices:
            return (None, None, [], f"Could not decode pixels in {fp.name}")

    first = slices[0]
    study_uid = _safe_str(ds, "StudyInstanceUID", f"STUDY-{first.patient_id}")
    series_uid = _safe_str(ds, "SeriesInstanceUID", f"SERIES-{study_uid}-{first.series_number}")
    return (study_uid, series_uid, slices, None)


def _assemble_hierarchy(
    records: list[tuple[str | None, str | None, list[SliceData], str | None]],
) -> tuple[list[PatientRecord], list[str]]:
    patients_map: dict[str, PatientRecord] = {}
    studies_map: dict[str, StudyRecord] = {}
    series_map: dict[str, SeriesData] = {}
    warnings: list[str] = []

    for study_uid, series_uid, slices, warn in records:
        if warn is not None:
            warnings.append(warn)
        if not slices or study_uid is None or series_uid is None:
            continue

        first = slices[0]
        pat_key = first.patient_id or first.patient_name or "UNKNOWN"
        if pat_key not in patients_map:
            patients_map[pat_key] = PatientRecord(
                patient_id=first.patient_id,
                patient_name=first.patient_name,
                patient_sex=first.patient_sex,
                patient_age=first.patient_age,
            )

        if study_uid not in studies_map:
            study = StudyRecord(
                study_instance_uid=study_uid,
                study_date=first.study_date,
                study_description=first.study_description,
                accession_number=first.accession_number,
                patient_id=first.patient_id,
                patient_name=first.patient_name,
                patient_sex=first.patient_sex,
                patient_age=first.patient_age,
                institution_name=first.institution_name,
                manufacturer_model=first.manufacturer_model,
            )
            studies_map[study_uid] = study
            patients_map[pat_key].studies.append(study)

        if series_uid not in series_map:
            ser = SeriesData(
                series_instance_uid=series_uid,
                series_number=first.series_number,
                series_description=first.series_description,
                modality=first.modality,
                study_instance_uid=study_uid,
                is_enhanced_multiframe=len(slices) > 1,
            )
            series_map[series_uid] = ser
            studies_map[study_uid].series_list.append(ser)

        series_map[series_uid].slices.extend(slices)

    for ser in series_map.values():
        ser.slices.sort(key=lambda s: (slice_position_along_normal(s), s.instance_number))

    def _series_sort_key(s: SeriesData) -> tuple[int, str]:
        try:
            return (int(s.series_number), s.series_description)
        except ValueError:
            return (999999, s.series_description)

    for study in studies_map.values():
        study.series_list.sort(key=_series_sort_key)

    return (list(patients_map.values()), warnings)


def load_dicom_headers(
    paths: list[str | Path],
    progress_cb: Callable[[int, int, str], None] | None = None,
    decode_middle_slices: bool = True,
) -> tuple[list[PatientRecord], list[str]]:
    """Phase 1 of Two-Phase Progressive Loading: fast header-only scan + instant middle-slice decode.

    Builds the full Patient -> Study -> Series hierarchy in milliseconds without waiting to decode
    every pixel frame, then decodes only the middle slice of each series for instant thumbnails
    and immediate viewport display.
    """
    files = collect_dicom_files(paths)
    if not files:
        return ([], ["No readable DICOM files found in the selected path(s)."])

    total = len(files)
    records: list[tuple[str | None, str | None, list[SliceData], str | None]] = []
    last_cb_t = 0.0

    for i, fp in enumerate(files):
        if progress_cb is not None:
            now = time.monotonic()
            if i == 0 or i + 1 == total or (now - last_cb_t) >= 0.03:
                last_cb_t = now
                progress_cb(i + 1, total, fp.name)
        records.append(_load_single_dicom_file(fp, header_only=True))

    patients, warnings = _assemble_hierarchy(records)

    # Decode only the middle slice of each series so thumbnails & initial viewports appear immediately
    if decode_middle_slices:
        for pat in patients:
            for st in pat.studies:
                for ser in st.series_list:
                    mid = ser.middle_slice
                    if mid is not None:
                        try:
                            mid.ensure_pixels_loaded()
                        except Exception as exc:
                            warnings.append(f"Could not decode preview slice in {ser.series_description}: {exc}")

    return (patients, warnings)


def decode_remaining_slices(
    patients: list[PatientRecord],
    priority_series_uid: str | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> int:
    """Phase 2 of Two-Phase Progressive Loading: stream-decode remaining slices outward from middle."""
    ordered_series: list[SeriesData] = []
    for pat in patients:
        for st in pat.studies:
            for ser in st.series_list:
                ordered_series.append(ser)

    if priority_series_uid is not None:
        ordered_series.sort(key=lambda s: 0 if s.series_instance_uid == priority_series_uid else 1)

    # Build slice decode queue expanding outward from middle of each series
    queue: list[SliceData] = []
    for ser in ordered_series:
        n = len(ser.slices)
        mid = n // 2
        indices = sorted(range(n), key=lambda idx: abs(idx - mid))
        for idx in indices:
            sl = ser.slices[idx]
            if not sl.is_pixel_loaded:
                queue.append(sl)

    total = len(queue)
    decoded = 0
    last_cb_t = 0.0
    for i, sl in enumerate(queue):
        if cancel_check is not None and cancel_check():
            break
        try:
            sl.ensure_pixels_loaded()
            decoded += 1
        except Exception as exc:
            logger.warning("Background slice decode failed for %s: %s", sl.file_path, exc)
        if progress_cb is not None:
            now = time.monotonic()
            if i == 0 or i + 1 == total or (now - last_cb_t) >= 0.04:
                last_cb_t = now
                progress_cb(i + 1, total, Path(sl.file_path).name)
    return decoded


def load_dicom_paths(
    paths: list[str | Path],
    progress_cb: Callable[[int, int, str], None] | None = None,
    max_workers: int | None = None,
    eager: bool = True,
) -> tuple[list[PatientRecord], list[str]]:
    """Load one or more DICOM files/directories into a Patient -> Study -> Series hierarchy.

    When `eager=False`, runs Phase 1 (`load_dicom_headers`) for instant startup.
    When `eager=True` (default), decodes all slices with lazy on-demand tag extraction.
    """
    if not eager:
        return load_dicom_headers(paths, progress_cb=progress_cb, decode_middle_slices=True)

    files = collect_dicom_files(paths)
    if not files:
        return ([], ["No readable DICOM files found in the selected path(s)."])

    total = len(files)
    workers = max(1, int(max_workers)) if max_workers is not None else 1
    use_parallel = total >= 8 and workers > 1

    last_cb_t = 0.0

    def _report_progress(done: int, fname: str) -> None:
        nonlocal last_cb_t
        if progress_cb is None:
            return
        now = time.monotonic()
        if done == 1 or done == total or (now - last_cb_t) >= 0.03:
            last_cb_t = now
            progress_cb(done, total, fname)

    records: list[tuple[str | None, str | None, list[SliceData], str | None]] = []
    if use_parallel:
        done_count = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_to_fp = {pool.submit(_load_single_dicom_file, fp, False): fp for fp in files}
            for fut in as_completed(fut_to_fp):
                fp = fut_to_fp[fut]
                done_count += 1
                _report_progress(done_count, fp.name)
                try:
                    records.append(fut.result())
                except Exception as exc:
                    records.append((None, None, [], f"Skipped unreadable file {fp.name}: {exc}"))
    else:
        for i, fp in enumerate(files):
            _report_progress(i + 1, fp.name)
            records.append(_load_single_dicom_file(fp, header_only=False))

    return _assemble_hierarchy(records)
