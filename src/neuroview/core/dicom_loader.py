"""Resilient DICOM loader supporting classic single-frame & Philips Enhanced MR multi-frame."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable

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
    arr = np.asarray(raw_frame)
    # Handle RGB / multi-channel secondary capture gracefully -> luminance float32
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = (
            0.299 * arr[..., 0].astype(np.float32)
            + 0.587 * arr[..., 1].astype(np.float32)
            + 0.114 * arr[..., 2].astype(np.float32)
        )
    else:
        arr = arr.astype(np.float32, copy=False)

    if slope != 1.0 or intercept != 0.0:
        arr = arr * np.float32(slope) + np.float32(intercept)
    else:
        arr = np.array(arr, dtype=np.float32, copy=True)

    # Note: MONOCHROME1 (bright = low value) is normalized so higher value = brighter in default display
    if photometric.upper() == "MONOCHROME1":
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        arr = (hi + lo) - arr

    # Replace any NaN/Inf defensively
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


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

    tags = extract_dicom_tags(ds)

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
                tags=tags if idx == 0 else [],  # Avoid duplicating tag lists across 200 multi-frames
            )
        )

    # Share tags reference across multi-frame slices cleanly
    if len(slices) > 1 and slices[0].tags:
        for sl in slices[1:]:
            sl.tags = slices[0].tags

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


def load_dicom_paths(
    paths: list[str | Path],
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[list[PatientRecord], list[str]]:
    """Load one or more DICOM files/directories into a Patient -> Study -> Series hierarchy.

    Returns `(patients, warnings)`. Corrupt or non-image files are safely logged into
    `warnings` and skipped without crashing.
    """
    files = collect_dicom_files(paths)
    warnings: list[str] = []
    if not files:
        return ([], ["No readable DICOM files found in the selected path(s)."])

    patients_map: dict[str, PatientRecord] = {}
    studies_map: dict[str, StudyRecord] = {}
    series_map: dict[str, SeriesData] = {}

    total = len(files)
    for i, fp in enumerate(files):
        if progress_cb is not None:
            progress_cb(i + 1, total, fp.name)
        try:
            ds = pydicom.dcmread(str(fp), force=True)
        except Exception as exc:
            warnings.append(f"Skipped unreadable file {fp.name}: {exc}")
            continue

        if "PixelData" not in ds:
            continue

        slices = _build_slices_from_dataset(ds, str(fp))
        if not slices:
            warnings.append(f"Could not decode pixels in {fp.name}")
            continue

        first = slices[0]
        study_uid = _safe_str(ds, "StudyInstanceUID", f"STUDY-{first.patient_id}")
        series_uid = _safe_str(ds, "SeriesInstanceUID", f"SERIES-{study_uid}-{first.series_number}")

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

    # Sort slices anatomically within each series, and sort series by SeriesNumber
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
