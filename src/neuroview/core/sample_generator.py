"""Synthetic Philips Ingenia Elition X 3T multi-series MRI DICOM generator.

Produces genuine, standards-compliant DICOM files (including Philips private tags,
oblique & orthogonal orientations, TR/TE/ET/DFOV metadata, and realistic 3D brain anatomy
with subtle hyperintense lesions) for instant demo, testing, and ML verification.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid


def _synthesize_brain_volume(
    nz: int = 24,
    ny: int = 256,
    nx: int = 256,
    contrast: str = "T2_STIR",
) -> np.ndarray:
    """Generate a realistic 3D brain MRI phantom with ventricles, sulci, skull, and subtle lesions."""
    zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
    z = (zz - (nz - 1) * 0.5) / max(nz * 0.5, 1.0)  # -1..1
    y = (yy - ny * 0.5) / (ny * 0.42)  # -1.2..1.2 (anterior=-, posterior=+)
    x = (xx - nx * 0.5) / (nx * 0.36)  # -1.4..1.4 (right=-, left=+)

    # Outer scalp & skull ellipsoid
    r_head = np.sqrt((x / 1.02) ** 2 + (y / 1.12) ** 2 + (z / 1.18) ** 2)
    r_brain = np.sqrt((x / 0.88) ** 2 + (y / 0.98) ** 2 + (z / 1.02) ** 2)

    vol = np.zeros((nz, ny, nx), dtype=np.float32)

    # Subtle scalp/fat ring
    scalp = (r_head <= 1.0) & (r_head > 0.93)
    skull = (r_head <= 0.93) & (r_brain > 1.0)
    brain = r_brain <= 1.0

    # Cortical gyri/sulci wavy pattern
    gyri = (
        np.sin(x * 11.5 + np.cos(y * 7.0) * 1.4)
        * np.cos(y * 10.5 + np.sin(z * 5.0) * 1.1)
        + 0.5 * np.sin((x + y) * 16.0 + z * 4.0)
    )
    cortex = brain & (r_brain > 0.72 + 0.05 * gyri)
    white_matter = brain & ~cortex

    # Interhemispheric fissure (midline CSF)
    fissure = brain & (np.abs(x) < 0.032) & (y < 0.85) & (y > -0.9)

    # Lateral ventricles (butterfly shape in mid-slices)
    v_left = (((x - 0.14) / 0.13) ** 2 + ((y - 0.02) / 0.32) ** 2 + ((z - 0.05) / 0.45) ** 2) < 1.0
    v_right = (((x + 0.14) / 0.13) ** 2 + ((y - 0.02) / 0.32) ** 2 + ((z - 0.05) / 0.45) ** 2) < 1.0
    ventricles = (v_left | v_right) & brain

    # Midbrain / brainstem / basal ganglia structures
    midbrain = (((x / 0.22) ** 2 + ((y - 0.08) / 0.18) ** 2 + ((z + 0.35) / 0.42) ** 2) < 1.0) & brain
    thalamus_l = (((x - 0.22) / 0.14) ** 2 + ((y - 0.08) / 0.20) ** 2 + ((z + 0.02) / 0.35) ** 2) < 1.0
    thalamus_r = (((x + 0.22) / 0.14) ** 2 + ((y - 0.08) / 0.20) ** 2 + ((z + 0.02) / 0.35) ** 2) < 1.0

    # Orbits / eyeballs anteriorly on inferior slices
    eye_l = (((x - 0.38) / 0.18) ** 2 + ((y + 0.88) / 0.18) ** 2 + ((z + 0.32) / 0.35) ** 2) < 1.0
    eye_r = (((x + 0.38) / 0.18) ** 2 + ((y + 0.88) / 0.18) ** 2 + ((z + 0.32) / 0.35) ** 2) < 1.0

    # Two subtle synthetic hyperintense focal lesions (for ML detection & ROI measurement demos!)
    lesion_1 = (((x - 0.42) / 0.11) ** 2 + ((y + 0.16) / 0.10) ** 2 + ((z - 0.08) / 0.26) ** 2) < 1.0
    lesion_2 = (((x + 0.34) / 0.08) ** 2 + ((y - 0.34) / 0.09) ** 2 + ((z - 0.15) / 0.22) ** 2) < 1.0

    if contrast == "T1":
        vol[scalp] = 1150.0
        vol[skull] = 120.0
        vol[white_matter] = 1350.0
        vol[cortex] = 920.0
        vol[thalamus_l | thalamus_r] = 1080.0
        vol[midbrain] = 1120.0
        vol[ventricles | fissure] = 280.0
        vol[eye_l | eye_r] = 450.0
        vol[lesion_1] = 1750.0
        vol[lesion_2] = 1650.0
    elif contrast == "FLAIR":
        vol[scalp] = 720.0
        vol[skull] = 90.0
        vol[white_matter] = 980.0
        vol[cortex] = 1220.0
        vol[thalamus_l | thalamus_r] = 1050.0
        vol[midbrain] = 1020.0
        vol[ventricles | fissure] = 210.0  # CSF suppressed on FLAIR
        vol[eye_l | eye_r] = 320.0
        vol[lesion_1] = 2450.0  # Bright lesion on FLAIR!
        vol[lesion_2] = 2250.0
    else:  # T2_STIR (matches reference Philips Ingenia image look!)
        vol[scalp] = 680.0
        vol[skull] = 85.0
        vol[white_matter] = 860.0
        vol[cortex] = 1240.0 + 180.0 * gyri[cortex]
        vol[thalamus_l | thalamus_r] = 940.0
        vol[midbrain] = 990.0
        vol[ventricles | fissure] = 1980.0  # Bright CSF on T2/STIR
        vol[eye_l | eye_r] = 1820.0
        vol[lesion_1] = 2380.0
        vol[lesion_2] = 2150.0

    # Smooth anatomy slightly + add mild Rician-like MRI texture & background noise
    from scipy import ndimage

    vol = ndimage.gaussian_filter(vol, sigma=(0.45, 1.1, 1.1))
    rng = np.random.default_rng(42 if contrast == "T2_STIR" else (77 if contrast == "T1" else 99))
    noise = rng.normal(0.0, 26.0, size=vol.shape).astype(np.float32)
    bg_noise = np.abs(rng.normal(0.0, 14.0, size=vol.shape).astype(np.float32))
    vol = np.where(r_head <= 1.08, np.maximum(vol + noise, 0.0), bg_noise)
    return np.clip(vol, 0.0, 4095.0).astype(np.uint16)


def _write_dicom_slice(
    out_path: Path,
    pixel_u16: np.ndarray,
    *,
    study_uid: str,
    series_uid: str,
    series_number: int,
    series_desc: str,
    instance_number: int,
    ipp: list[float],
    iop: list[float],
    pixel_spacing: list[float],
    slice_thickness: float,
    tr: float,
    te: float,
    et: int,
    wc: float,
    ww: float,
) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid

    # Patient & Study metadata (synthetic Philips Ingenia Elition X 3T demo)
    ds.PatientID = "NV-2026-001"
    ds.PatientName = "PHANTOM^NEUROVIEW^DEMO"
    ds.PatientSex = "M"
    ds.PatientAge = "032Y"
    ds.StudyDate = "20261226"
    ds.StudyTime = "172812.86"
    ds.AcquisitionTime = "172812.86"
    ds.AccessionNumber = "111033"
    ds.StudyDescription = "MRI Brain / TMJ Demo (Philips 3T)"
    ds.Modality = "MR"
    ds.Manufacturer = "Philips Medical Systems"
    ds.ManufacturerModelName = "Ingenia Elition X"
    ds.StationName = "PHILIPS-L25KC8M"
    ds.InstitutionName = "NeuroView Clinical Lab"
    ds.MagneticFieldStrength = 3.0
    ds.ReceiveCoilName = "MULTI COIL"

    ds.SeriesNumber = series_number
    ds.SeriesDescription = series_desc
    ds.InstanceNumber = instance_number
    ds.RepetitionTime = tr
    ds.EchoTime = te
    ds.EchoTrainLength = et
    ds.FlipAngle = 90.0

    # Spatial geometry
    ds.Rows, ds.Columns = pixel_u16.shape
    ds.PixelSpacing = [f"{pixel_spacing[0]:.4f}", f"{pixel_spacing[1]:.4f}"]
    ds.SliceThickness = f"{slice_thickness:.2f}"
    ds.SpacingBetweenSlices = f"{slice_thickness:.2f}"
    ds.ImagePositionPatient = [f"{v:.4f}" for v in ipp]
    ds.ImageOrientationPatient = [f"{v:.6f}" for v in iop]
    ds.SliceLocation = f"{ipp[2]:.2f}"

    # Pixel format & Windowing
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.WindowCenter = f"{wc:.2f}"
    ds.WindowWidth = f"{ww:.2f}"
    ds.RescaleIntercept = "0.0"
    ds.RescaleSlope = "1.0"
    ds.PixelData = pixel_u16.tobytes()

    # Philips private tags (for verifying Philips tag inspector & scaling parser)
    ds.add_new((0x2001, 0x0010), "LO", "Philips Imaging DD 001")
    ds.add_new((0x2001, 0x100A), "IS", instance_number)
    ds.add_new((0x2001, 0x1020), "LO", "TSE_STIR")
    ds.add_new((0x2005, 0x0010), "LO", "Philips MR Imaging DD 001")
    ds.add_new((0x2005, 0x100D), "FL", 0.0)
    ds.add_new((0x2005, 0x100E), "FL", 1.0)
    ds.add_new((0x2005, 0x1020), "SH", "dS HeadNeck 32")

    ds.save_as(str(out_path), enforce_file_format=True)


def generate_sample_philips_study(target_dir: str | Path) -> Path:
    """Generate a 3-series Philips 3T MRI DICOM study (Axial STIR, Sagittal T1, Coronal FLAIR).

    Includes orthogonal & slightly oblique orientations so Localizer scout lines,
    oblique edge labels (e.g. AL/PR/RA/LP), 3D MPR, and ML lesion detection all work immediately.
    """
    root = Path(target_dir)
    root.mkdir(parents=True, exist_ok=True)

    study_uid = generate_uid()

    # Series 1: Axial eeSTIR_longTE (24 slices, slight obliquity -> AL/PR/RA/LP labels!)
    s1_dir = root / "803_eeSTIR_longTE_WT_NV_SENSE"
    s1_dir.mkdir(exist_ok=True)
    vol_stir = _synthesize_brain_volume(nz=24, ny=256, nx=256, contrast="T2_STIR")
    s1_uid = generate_uid()
    # Slight 25-deg in-plane obliquity -> produces clinical RA / LP / AL / PR labels
    import math

    ang = math.radians(24.0)
    c, s = math.cos(ang), math.sin(ang)
    iop_oblique_ax = [c, s, 0.0, -s, c, 0.0]
    for idx in range(vol_stir.shape[0]):
        z_mm = -34.5 + idx * 3.0
        _write_dicom_slice(
            s1_dir / f"IM_{idx + 1:04d}.dcm",
            vol_stir[idx],
            study_uid=study_uid,
            series_uid=s1_uid,
            series_number=803,
            series_desc="eeSTIR_longTE WT NV SENSE",
            instance_number=idx + 1,
            ipp=[-89.5, -89.5, z_mm],
            iop=iop_oblique_ax,
            pixel_spacing=[0.70, 0.70],
            slice_thickness=3.0,
            tr=2463.10,
            te=60.0,
            et=17,
            wc=1044.74,
            ww=2277.49,
        )

    # Series 2: Sagittal T1W_TSE (20 slices -> enables Localizer scout lines on Axial!)
    s2_dir = root / "401_SAG_T1W_TSE"
    s2_dir.mkdir(exist_ok=True)
    vol_t1 = _synthesize_brain_volume(nz=24, ny=256, nx=256, contrast="T1")
    s2_uid = generate_uid()
    # Resample 20 sagittal slices across X
    x_indices = np.linspace(48, 208, 20).astype(int)
    for idx, x_i in enumerate(x_indices):
        sag_img = vol_t1[::-1, :, x_i]  # (24, 256)
        from scipy import ndimage

        sag_256 = ndimage.zoom(sag_img, (256 / sag_img.shape[0], 1.0), order=1).astype(np.uint16)
        x_mm = -56.0 + idx * 5.8
        _write_dicom_slice(
            s2_dir / f"IM_{idx + 1:04d}.dcm",
            sag_256,
            study_uid=study_uid,
            series_uid=s2_uid,
            series_number=401,
            series_desc="SAG_T1W_TSE",
            instance_number=idx + 1,
            ipp=[x_mm, -89.5, 45.0],
            iop=[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],  # Sagittal: row=+P, col=-H(F)
            pixel_spacing=[0.70, 0.70],
            slice_thickness=4.0,
            tr=550.0,
            te=12.0,
            et=5,
            wc=720.0,
            ww=1450.0,
        )

    # Series 3: Axial T2_FLAIR_3D (32 slices, higher Z-res for crisp 3D MPR & ML lesion detection!)
    s3_dir = root / "501_AX_FLAIR_3D_ML"
    s3_dir.mkdir(exist_ok=True)
    vol_flair = _synthesize_brain_volume(nz=32, ny=256, nx=256, contrast="FLAIR")
    s3_uid = generate_uid()
    for idx in range(vol_flair.shape[0]):
        z_mm = -40.0 + idx * 2.5
        _write_dicom_slice(
            s3_dir / f"IM_{idx + 1:04d}.dcm",
            vol_flair[idx],
            study_uid=study_uid,
            series_uid=s3_uid,
            series_number=501,
            series_desc="AX_FLAIR_3D_ML",
            instance_number=idx + 1,
            ipp=[-89.5, -89.5, z_mm],
            iop=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # Pure axial: R/L/A/P
            pixel_spacing=[0.70, 0.70],
            slice_thickness=2.5,
            tr=4800.0,
            te=125.0,
            et=21,
            wc=1050.0,
            ww=2300.0,
        )

    return root
