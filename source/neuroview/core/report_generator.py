"""Industry-standard clinical Radiology Report & Documentation Generator (PDF & DOCX).

Strictly headless (zero Qt dependencies) so the same report engine powers both desktop Qt6
and future web/FastAPI exports. Supports A4, Letter, and Legal page sizes and 1-up, 2-up,
4-up, and Smart Auto figure grids with per-slice annotations and clinician comments.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from neuroview.core.geometry import format_slice_location
from neuroview.core.measurements import MeasurementItem, MeasurementStore
from neuroview.core.models import SeriesData, StudyRecord
from neuroview.ml.base import DetectionOutput

PageSizeName = Literal["A4", "Letter", "Legal"]
GridLayoutMode = Literal["1-up", "2-up", "4-up", "Auto"]

PAGE_SIZES_MM: dict[str, tuple[float, float]] = {
    "A4": (210.0, 297.0),
    "Letter": (215.9, 279.4),
    "Legal": (215.9, 355.6),
}


@dataclass
class SliceNoteRecord:
    """Per-slice clinician comment and explicit report-inclusion override."""

    comment: str = ""
    included: bool | None = None  # None = follow auto rule; True/False = explicit override


class SliceNoteStore:
    """Stores clinician slice comments and manual key-image bookmarks per `(series_uid, slice_index)`."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, int], SliceNoteRecord] = {}

    def get(self, series_uid: str, slice_index: int) -> SliceNoteRecord:
        return self._records.get((series_uid, slice_index), SliceNoteRecord())

    def set_comment(self, series_uid: str, slice_index: int, comment: str) -> None:
        key = (series_uid, slice_index)
        rec = self._records.setdefault(key, SliceNoteRecord())
        rec.comment = comment
        if comment.strip() and rec.included is None:
            rec.included = True

    def set_included(self, series_uid: str, slice_index: int, included: bool | None) -> None:
        key = (series_uid, slice_index)
        rec = self._records.setdefault(key, SliceNoteRecord())
        rec.included = included

    def get_comment(self, series_uid: str, slice_index: int) -> str:
        rec = self._records.get((series_uid, slice_index))
        return rec.comment if rec is not None else ""

    def get_noted_slices(self, series_uid: str) -> set[int]:
        """Return slice indices in a series that have a non-empty comment or manual inclusion bookmark."""
        return {
            s_idx
            for (s_uid, s_idx), rec in self._records.items()
            if s_uid == series_uid and (bool(rec.comment.strip()) or rec.included is True)
        }

    def clear(self) -> None:
        self._records.clear()


@dataclass
class ReportSliceCandidate:
    """Single candidate slice for documentation with auto/manual inclusion status and badges."""

    series_uid: str
    series_number: str
    series_description: str
    slice_index: int
    total_slices: int
    location_text: str
    included: bool
    annotation_count: int
    ml_finding_count: int
    comment: str
    measurement_summaries: list[str] = field(default_factory=list)


def collect_report_slice_candidates(
    series_list: list[SeriesData],
    measurement_store: MeasurementStore,
    note_store: SliceNoteStore,
    detection_output: DetectionOutput | None = None,
    auto_include_annotated: bool = True,
    auto_include_ml: bool = True,
) -> list[ReportSliceCandidate]:
    """Build ordered list of candidate slices (annotated, commented, ML-detected, or bookmarked)."""
    candidates: list[ReportSliceCandidate] = []
    for ser in series_list:
        uid = ser.series_instance_uid
        ann_slices = set(measurement_store.get_annotated_slices(uid).keys())
        noted_slices = note_store.get_noted_slices(uid)
        explicit_keys = {
            s_idx for (s_uid, s_idx) in note_store._records.keys() if s_uid == uid
        }
        ml_slices: dict[int, int] = {}
        if detection_output is not None and detection_output.series_uid == uid:
            for f in detection_output.findings:
                ml_slices[f.slice_index] = ml_slices.get(f.slice_index, 0) + 1

        all_indices = sorted(
            idx for idx in (ann_slices | noted_slices | explicit_keys | set(ml_slices.keys()))
            if 0 <= idx < ser.num_slices
        )
        for idx in all_indices:
            rec = note_store.get(uid, idx)
            items = measurement_store.get_for_slice(uid, idx)
            ml_cnt = ml_slices.get(idx, 0)
            auto_yes = (
                bool(rec.comment.strip())
                or (auto_include_annotated and len(items) > 0)
                or (auto_include_ml and ml_cnt > 0)
            )
            included = rec.included if rec.included is not None else auto_yes
            sl = ser.get_slice(idx)
            loc = format_slice_location(sl) if sl is not None else ""
            summaries = [
                f"{m.kind.value.replace('_', ' ').title()}: {m.summary_text.replace(chr(10), ' · ')}"
                for m in items
            ]
            candidates.append(
                ReportSliceCandidate(
                    series_uid=uid,
                    series_number=ser.series_number,
                    series_description=ser.series_description,
                    slice_index=idx,
                    total_slices=ser.num_slices,
                    location_text=loc,
                    included=included,
                    annotation_count=len(items),
                    ml_finding_count=ml_cnt,
                    comment=rec.comment,
                    measurement_summaries=summaries,
                )
            )
    return candidates


@dataclass
class ReportFigure:
    """Rendered key diagnostic image paired with slice metadata, measurements, and clinician comment."""

    series_number: str
    series_description: str
    slice_index: int
    total_slices: int
    location_text: str
    png_bytes: bytes
    comment: str = ""
    measurements: list[str] = field(default_factory=list)
    physics_caption: str = ""


@dataclass
class ReportConfig:
    """User-configurable clinical report metadata, layout, and template options."""

    page_size: PageSizeName = "A4"
    grid_layout: GridLayoutMode = "2-up"
    institution_name: str = "NeuroView Clinical Imaging Center"
    department: str = "Department of Diagnostic Radiology"
    report_title: str = "DIAGNOSTIC IMAGING REPORT"
    radiologist_name: str = "Dr. Attending Radiologist, MD"
    referring_physician: str = "Referring Clinician"
    clinical_indication: str = "Routine neurological MRI evaluation."
    impression: str = "See annotated key findings and quantitative measurements above."
    include_demographics: bool = True
    include_technique: bool = True
    include_figures: bool = True
    include_measurements_table: bool = True
    include_ml_summary: bool = True
    include_signature: bool = True
    report_date: str = field(default_factory=lambda: datetime.now().strftime("%d-%b-%Y %H:%M"))


def _chunk_figures_for_layout(
    figures: list[ReportFigure],
    layout: GridLayoutMode,
) -> list[tuple[int, list[ReportFigure]]]:
    """Partition figures into rows of `(columns_per_row, row_figures)` respecting 1-up/2-up/4-up/Auto."""
    if not figures:
        return []
    if layout == "1-up":
        return [(1, [f]) for f in figures]
    if layout == "2-up":
        return [(2, figures[i : i + 2]) for i in range(0, len(figures), 2)]
    if layout == "4-up":
        # 4-up = 2 columns x 2 rows compact cards
        return [(2, figures[i : i + 2]) for i in range(0, len(figures), 2)]

    # Smart Auto: detailed comments or >=3 measurements get full-width 1-up; compact figures pair 2-up
    rows: list[tuple[int, list[ReportFigure]]] = []
    pair_buf: list[ReportFigure] = []
    for fig in figures:
        is_detailed = len(fig.comment.strip()) > 110 or len(fig.measurements) >= 3
        if is_detailed:
            if pair_buf:
                rows.append((2, list(pair_buf)))
                pair_buf.clear()
            rows.append((1, [fig]))
        else:
            pair_buf.append(fig)
            if len(pair_buf) == 2:
                rows.append((2, list(pair_buf)))
                pair_buf.clear()
    if pair_buf:
        rows.append((2, list(pair_buf)))
    return rows


def _build_technique_lines(series_list: list[SeriesData]) -> list[str]:
    lines: list[str] = []
    for ser in series_list:
        sl = ser.middle_slice
        parts = [f"Se {ser.series_number}: {ser.display_title} ({ser.num_slices} slices, {ser.modality})"]
        if sl is not None:
            phys: list[str] = []
            if sl.repetition_time is not None:
                phys.append(f"TR {sl.repetition_time:.0f} ms")
            if sl.echo_time is not None:
                phys.append(f"TE {sl.echo_time:.1f} ms")
            if sl.slice_thickness is not None:
                phys.append(f"Thk {sl.slice_thickness:.1f} mm")
            if sl.magnetic_field_strength:
                phys.append(sl.magnetic_field_strength)
            if phys:
                parts.append(" — " + ", ".join(phys))
        lines.append("".join(parts))
    return lines


# ======================================================================
# PDF Report Builder (ReportLab — Industry-Standard Clinical Template)
# ======================================================================
def generate_pdf_report(
    out_path: str | Path,
    config: ReportConfig,
    study: StudyRecord | None,
    series_list: list[SeriesData],
    figures: list[ReportFigure],
    measurements: list[MeasurementItem],
    detection_output: DetectionOutput | None = None,
) -> Path:
    """Generate a formatted clinical radiology PDF report in A4, Letter, or Legal size."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4, legal, letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        HRFlowable,
        Image as RLImage,
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    size_map = {"A4": A4, "Letter": letter, "Legal": legal}
    pagesize = size_map.get(config.page_size, A4)
    page_w, page_h = pagesize
    margin_x = 16 * mm
    margin_top = 16 * mm
    margin_bottom = 18 * mm
    usable_w = page_w - 2 * margin_x

    navy = colors.HexColor("#0F2C59")
    accent = colors.HexColor("#007ACC")
    slate = colors.HexColor("#334155")
    muted = colors.HexColor("#64748B")
    bg_light = colors.HexColor("#F4F7FB")
    border_col = colors.HexColor("#CBD5E1")
    warn_bg = colors.HexColor("#FFF7ED")
    warn_border = colors.HexColor("#F59E0B")

    styles = getSampleStyleSheet()
    st_inst = ParagraphStyle("NVInst", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=14, textColor=colors.white, leading=17)
    st_dept = ParagraphStyle("NVDept", parent=styles["Normal"], fontName="Helvetica", fontSize=9, textColor=colors.HexColor("#CBD5E1"), leading=12)
    st_title = ParagraphStyle("NVTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11, textColor=colors.white, alignment=TA_RIGHT, leading=14)
    st_meta_r = ParagraphStyle("NVMetaR", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, textColor=colors.HexColor("#E2E8F0"), alignment=TA_RIGHT, leading=11)
    st_sec = ParagraphStyle("NVSec", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, textColor=navy, spaceBefore=9, spaceAfter=4, leading=13)
    st_body = ParagraphStyle("NVBody", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, textColor=slate, leading=13)
    st_small = ParagraphStyle("NVSmall", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, textColor=muted, leading=11)
    st_cap_title = ParagraphStyle("NVCapT", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.6, textColor=navy, leading=11)
    st_cap_body = ParagraphStyle("NVCapB", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, textColor=slate, leading=10.8)
    st_tbl_hdr = ParagraphStyle("NVTH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.3, textColor=colors.white, leading=10.5)
    st_tbl_cell = ParagraphStyle("NVTC", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, textColor=slate, leading=10.5)

    def _esc(txt: str) -> str:
        return (
            txt.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\n", "<br/>")
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Custom footer with Page X of Y + Confidentiality line
    class _NumberedCanvas(SimpleDocTemplate):
        pass

    from reportlab.pdfgen import canvas as rl_canvas

    class _ClinicalCanvas(rl_canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_page_states: list[dict] = []

        def showPage(self):
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self._draw_footer(total_pages)
                super().showPage()
            super().save()

        def _draw_footer(self, total_pages: int):
            self.saveState()
            self.setStrokeColor(border_col)
            self.setLineWidth(0.6)
            self.line(margin_x, 12.5 * mm, page_w - margin_x, 12.5 * mm)
            self.setFont("Helvetica", 7.5)
            self.setFillColor(muted)
            self.drawString(
                margin_x,
                8.5 * mm,
                f"CONFIDENTIAL MEDICAL RECORD  ·  {config.institution_name}  ·  Generated {config.report_date}",
            )
            self.drawRightString(
                page_w - margin_x,
                8.5 * mm,
                f"Page {self._pageNumber} of {total_pages}  ({config.page_size})",
            )
            self.restoreState()

    doc = SimpleDocTemplate(
        str(out_file),
        pagesize=pagesize,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_top,
        bottomMargin=margin_bottom,
        title=config.report_title,
        author=config.radiologist_name,
    )

    story: list = []

    # 1. Institutional Header Banner
    acc = study.accession_number if study and study.accession_number else "N/A"
    hdr_tbl = Table(
        [
            [
                Paragraph(f"{_esc(config.institution_name)}<br/><font size='8.5' color='#CBD5E1'>{_esc(config.department)}</font>", st_inst),
                Paragraph(f"{_esc(config.report_title)}<br/><font size='8.5' color='#E2E8F0'>Report Date: {_esc(config.report_date)} · Acc: {_esc(acc)}</font>", st_title),
            ]
        ],
        colWidths=[usable_w * 0.58, usable_w * 0.42],
    )
    hdr_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), navy),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(hdr_tbl)
    story.append(HRFlowable(width="100%", thickness=2.0, color=accent, spaceBefore=0, spaceAfter=8))

    # 2. Patient & Examination Demographics Table
    if config.include_demographics:
        pat_name = study.patient_name if study else "N/A"
        pat_id = study.patient_id if study else "N/A"
        sex_age = " / ".join(p for p in ((study.patient_sex if study else ""), (study.patient_age if study else "")) if p) or "N/A"
        study_date = study.study_date if study and study.study_date else "N/A"
        study_desc = study.study_description if study and study.study_description else "N/A"
        scanner = study.manufacturer_model if study and study.manufacturer_model else "DICOM"
        modality = series_list[0].modality if series_list else "MR"

        demo_rows = [
            [Paragraph("<b>Patient Name:</b>", st_tbl_cell), Paragraph(_esc(pat_name), st_tbl_cell),
             Paragraph("<b>Patient ID:</b>", st_tbl_cell), Paragraph(_esc(pat_id), st_tbl_cell)],
            [Paragraph("<b>Sex / Age:</b>", st_tbl_cell), Paragraph(_esc(sex_age), st_tbl_cell),
             Paragraph("<b>Study Date:</b>", st_tbl_cell), Paragraph(_esc(study_date), st_tbl_cell)],
            [Paragraph("<b>Examination:</b>", st_tbl_cell), Paragraph(_esc(study_desc), st_tbl_cell),
             Paragraph("<b>Modality / Scanner:</b>", st_tbl_cell), Paragraph(_esc(f"{modality} · {scanner}"), st_tbl_cell)],
            [Paragraph("<b>Referring Physician:</b>", st_tbl_cell), Paragraph(_esc(config.referring_physician), st_tbl_cell),
             Paragraph("<b>Reporting Radiologist:</b>", st_tbl_cell), Paragraph(_esc(config.radiologist_name), st_tbl_cell)],
        ]
        demo_tbl = Table(
            demo_rows,
            colWidths=[usable_w * 0.19, usable_w * 0.31, usable_w * 0.21, usable_w * 0.29],
        )
        demo_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), bg_light),
                    ("BOX", (0, 0), (-1, -1), 0.75, border_col),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, border_col),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(demo_tbl)
        story.append(Spacer(1, 6))

    # 3. Clinical Indication
    if config.clinical_indication.strip():
        story.append(Paragraph("CLINICAL INDICATION", st_sec))
        story.append(Paragraph(_esc(config.clinical_indication.strip()), st_body))

    # 4. Imaging Technique Summary
    if config.include_technique and series_list:
        story.append(Paragraph("TECHNIQUE &amp; ACQUISITION SUMMARY", st_sec))
        for line in _build_technique_lines(series_list):
            story.append(Paragraph(f"• {_esc(line)}", st_body))

    # 5. Key Annotated Images & Slice Findings (1-up / 2-up / 4-up / Auto Grid)
    if config.include_figures and figures:
        story.append(Paragraph(f"KEY ANNOTATED IMAGES &amp; SLICE FINDINGS ({config.grid_layout})", st_sec))
        rows = _chunk_figures_for_layout(figures, config.grid_layout)
        fig_num = 1
        compact_4up = config.grid_layout == "4-up"

        for cols_per_row, row_figs in rows:
            if cols_per_row == 1:
                fig = row_figs[0]
                img_side = min(usable_w * 0.56, 108 * mm)
                img_flow = RLImage(io.BytesIO(fig.png_bytes), width=img_side, height=img_side)

                loc_part = f" · Loc {fig.location_text}" if fig.location_text else ""
                cap_parts = [
                    f"<b>Fig. {fig_num} — Se {fig.series_number}: {_esc(fig.series_description)}</b>",
                    f"<font color='#64748B'>Slice {fig.slice_index + 1}/{fig.total_slices}{_esc(loc_part)}</font>",
                ]
                if fig.physics_caption:
                    cap_parts.append(f"<font size='7.8' color='#64748B'>{_esc(fig.physics_caption)}</font>")
                if fig.measurements:
                    cap_parts.append("<b>Measurements:</b><br/>" + "<br/>".join(f"• {_esc(m)}" for m in fig.measurements))
                if fig.comment.strip():
                    cap_parts.append(f"<b>Clinician Notes:</b><br/>{_esc(fig.comment.strip())}")
                else:
                    cap_parts.append("<i>No additional slice comments recorded.</i>")

                card = Table(
                    [[img_flow, Paragraph("<br/><br/>".join(cap_parts), st_cap_body)]],
                    colWidths=[img_side + 10, usable_w - img_side - 10],
                )
                card.setStyle(
                    TableStyle(
                        [
                            ("BOX", (0, 0), (-1, -1), 0.75, border_col),
                            ("BACKGROUND", (0, 0), (0, 0), colors.black),
                            ("BACKGROUND", (1, 0), (1, 0), bg_light),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("ALIGN", (0, 0), (0, 0), "CENTER"),
                            ("LEFTPADDING", (0, 0), (0, 0), 4),
                            ("RIGHTPADDING", (0, 0), (0, 0), 4),
                            ("TOPPADDING", (0, 0), (0, 0), 4),
                            ("BOTTOMPADDING", (0, 0), (0, 0), 4),
                            ("LEFTPADDING", (1, 0), (1, 0), 9),
                            ("RIGHTPADDING", (1, 0), (1, 0), 8),
                            ("TOPPADDING", (1, 0), (1, 0), 8),
                            ("BOTTOMPADDING", (1, 0), (1, 0), 8),
                        ]
                    )
                )
                story.append(KeepTogether([card, Spacer(1, 6)]))
                fig_num += 1
            else:
                # 2-column grid row (used for 2-up, 4-up, and Auto pairs)
                cell_w = (usable_w - 6) / 2.0
                img_side = min(cell_w - 10, (58 * mm) if compact_4up else (76 * mm))
                cells = []
                for fig in row_figs:
                    loc_part = f" · Loc {fig.location_text}" if fig.location_text else ""
                    img_flow = RLImage(io.BytesIO(fig.png_bytes), width=img_side, height=img_side)
                    lines = [f"<b>Fig. {fig_num} — Se {fig.series_number}: {_esc(fig.series_description)}</b>"]
                    lines.append(f"<font color='#64748B'>Im {fig.slice_index + 1}/{fig.total_slices}{_esc(loc_part)}</font>")
                    if fig.measurements:
                        lines.append("<br/>".join(f"• {_esc(m)}" for m in fig.measurements[:4]))
                    if fig.comment.strip():
                        lines.append(f"<b>Note:</b> {_esc(fig.comment.strip())}")

                    inner = Table(
                        [[img_flow], [Paragraph("<br/>".join(lines), st_cap_body)]],
                        colWidths=[cell_w - 2],
                    )
                    inner.setStyle(
                        TableStyle(
                            [
                                ("BOX", (0, 0), (-1, -1), 0.7, border_col),
                                ("BACKGROUND", (0, 0), (0, 0), colors.black),
                                ("BACKGROUND", (0, 1), (0, 1), bg_light),
                                ("ALIGN", (0, 0), (0, 0), "CENTER"),
                                ("TOPPADDING", (0, 0), (0, 0), 4),
                                ("BOTTOMPADDING", (0, 0), (0, 0), 4),
                                ("LEFTPADDING", (0, 1), (0, 1), 6),
                                ("RIGHTPADDING", (0, 1), (0, 1), 6),
                                ("TOPPADDING", (0, 1), (0, 1), 5),
                                ("BOTTOMPADDING", (0, 1), (0, 1), 6),
                            ]
                        )
                    )
                    cells.append(inner)
                    fig_num += 1
                while len(cells) < 2:
                    cells.append("")
                grid_row = Table([cells], colWidths=[cell_w, cell_w])
                grid_row.setStyle(
                    TableStyle(
                        [
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 0),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                            ("TOPPADDING", (0, 0), (-1, -1), 0),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                        ]
                    )
                )
                story.append(KeepTogether([grid_row, Spacer(1, 5 if compact_4up else 7)]))

    # 6. Quantitative Measurements Summary Table
    if config.include_measurements_table and measurements:
        story.append(Paragraph("QUANTITATIVE MEASUREMENTS &amp; ROI SUMMARY", st_sec))
        ser_lookup = {s.series_instance_uid: f"Se {s.series_number}" for s in series_list}
        t_rows = [
            [
                Paragraph("Type", st_tbl_hdr),
                Paragraph("Series", st_tbl_hdr),
                Paragraph("Slice", st_tbl_hdr),
                Paragraph("Label", st_tbl_hdr),
                Paragraph("Measured Value / Statistics", st_tbl_hdr),
            ]
        ]
        for m in measurements:
            t_rows.append(
                [
                    Paragraph(_esc(m.kind.value.replace("_", " ").title()), st_tbl_cell),
                    Paragraph(_esc(ser_lookup.get(m.series_uid, "—")), st_tbl_cell),
                    Paragraph(f"Im {m.slice_index + 1}", st_tbl_cell),
                    Paragraph(_esc(m.label or "—"), st_tbl_cell),
                    Paragraph(_esc(m.summary_text.replace("\n", " · ")), st_tbl_cell),
                ]
            )
        m_tbl = Table(
            t_rows,
            colWidths=[usable_w * 0.16, usable_w * 0.12, usable_w * 0.10, usable_w * 0.18, usable_w * 0.44],
            repeatRows=1,
        )
        m_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, bg_light]),
                    ("BOX", (0, 0), (-1, -1), 0.7, border_col),
                    ("INNERGRID", (0, 0), (-1, -1), 0.35, border_col),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(m_tbl)

    # 7. Optional ML / AI Findings Section
    if config.include_ml_summary and detection_output is not None and detection_output.findings:
        story.append(Paragraph(f"COMPUTER-AIDED DETECTION SUMMARY ({_esc(detection_output.detector_name)})", st_sec))
        disc = Table(
            [[Paragraph("<b>Clinical Notice:</b> Automated ML findings are provided as a screening aid only and must be verified by a qualified radiologist.", st_small)]],
            colWidths=[usable_w],
        )
        disc.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), warn_bg),
                    ("BOX", (0, 0), (-1, -1), 0.6, warn_border),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(disc)
        story.append(Spacer(1, 4))
        ml_rows = [
            [
                Paragraph("Finding", st_tbl_hdr),
                Paragraph("Slice", st_tbl_hdr),
                Paragraph("Confidence", st_tbl_hdr),
                Paragraph("Area (mm²)", st_tbl_hdr),
                Paragraph("Mean / Max Signal", st_tbl_hdr),
            ]
        ]
        for f in detection_output.findings[:25]:
            ml_rows.append(
                [
                    Paragraph(_esc(f.label), st_tbl_cell),
                    Paragraph(f"Im {f.slice_index + 1}", st_tbl_cell),
                    Paragraph(f"{f.confidence * 100:.0f}%", st_tbl_cell),
                    Paragraph(f"{f.area_mm2:.1f}", st_tbl_cell),
                    Paragraph(f"{f.mean_intensity:.1f} / {f.max_intensity:.1f}", st_tbl_cell),
                ]
            )
        ml_tbl = Table(
            ml_rows,
            colWidths=[usable_w * 0.30, usable_w * 0.12, usable_w * 0.16, usable_w * 0.18, usable_w * 0.24],
            repeatRows=1,
        )
        ml_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), slate),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, bg_light]),
                    ("BOX", (0, 0), (-1, -1), 0.7, border_col),
                    ("INNERGRID", (0, 0), (-1, -1), 0.35, border_col),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.append(ml_tbl)

    # 8. Impression / Conclusion Callout
    if config.impression.strip():
        story.append(Paragraph("IMPRESSION / CONCLUSION", st_sec))
        imp_tbl = Table([[Paragraph(_esc(config.impression.strip()), st_body)]], colWidths=[usable_w])
        imp_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), bg_light),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.0, accent),
                    ("BOX", (0, 0), (-1, -1), 0.5, border_col),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(imp_tbl)

    # 9. Electronic Signature Block
    if config.include_signature:
        story.append(Spacer(1, 12))
        sig_tbl = Table(
            [
                [
                    Paragraph(f"<b>Electronically Signed By:</b><br/>{_esc(config.radiologist_name)}", st_body),
                    Paragraph(f"<b>Date / Time:</b><br/>{_esc(config.report_date)}", st_body),
                ]
            ],
            colWidths=[usable_w * 0.65, usable_w * 0.35],
        )
        sig_tbl.setStyle(
            TableStyle(
                [
                    ("LINEABOVE", (0, 0), (-1, 0), 0.8, border_col),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        story.append(KeepTogether([sig_tbl]))

    doc.build(story, canvasmaker=_ClinicalCanvas)
    return out_file


# ======================================================================
# DOCX Report Builder (python-docx — Industry-Standard Word Template)
# ======================================================================
def _docx_set_cell_bg(cell, hex_color: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color.lstrip("#"))
    tc_pr.append(shd)


def _docx_set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _docx_set_table_borders(table, color: str = "CBD5E1", sz: str = "4") -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color.lstrip("#"))
        borders.append(el)
    tbl_pr.append(borders)


def generate_docx_report(
    out_path: str | Path,
    config: ReportConfig,
    study: StudyRecord | None,
    series_list: list[SeriesData],
    figures: list[ReportFigure],
    measurements: list[MeasurementItem],
    detection_output: DetectionOutput | None = None,
) -> Path:
    """Generate a formatted Microsoft Word (.docx) clinical radiology report in A4, Letter, or Legal size."""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Mm, Pt, RGBColor

    doc = Document()

    # Exact A4 / Letter / Legal page dimensions
    sec = doc.sections[0]
    w_mm, h_mm = PAGE_SIZES_MM.get(config.page_size, PAGE_SIZES_MM["A4"])
    sec.page_width = Mm(w_mm)
    sec.page_height = Mm(h_mm)
    sec.left_margin = Mm(16)
    sec.right_margin = Mm(16)
    sec.top_margin = Mm(15)
    sec.bottom_margin = Mm(16)
    usable_mm = w_mm - 32.0

    # Base font
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.5)
    normal.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    navy_rgb = RGBColor(0x0F, 0x2C, 0x59)
    muted_rgb = RGBColor(0x64, 0x74, 0x8B)
    white_rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Header & Footer
    footer = sec.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    frun = fp.add_run(
        f"CONFIDENTIAL MEDICAL RECORD  ·  {config.institution_name}  ·  "
        f"{config.report_date}  ·  Page Size: {config.page_size}"
    )
    frun.font.size = Pt(8)
    frun.font.color.rgb = muted_rgb

    def _add_section_heading(text: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(10.5)
        r.font.color.rgb = navy_rgb

    # 1. Institutional Header Banner Table
    acc = study.accession_number if study and study.accession_number else "N/A"
    hdr = doc.add_table(rows=1, cols=2)
    hdr.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr.autofit = False
    hdr.columns[0].width = Mm(usable_mm * 0.58)
    hdr.columns[1].width = Mm(usable_mm * 0.42)
    for cell in hdr.rows[0].cells:
        _docx_set_cell_bg(cell, "0F2C59")
        _docx_set_cell_margins(cell, 110, 110, 140, 140)

    p0 = hdr.cell(0, 0).paragraphs[0]
    r_inst = p0.add_run(config.institution_name + "\n")
    r_inst.bold = True
    r_inst.font.size = Pt(13)
    r_inst.font.color.rgb = white_rgb
    r_dept = p0.add_run(config.department)
    r_dept.font.size = Pt(8.5)
    r_dept.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    p1 = hdr.cell(0, 1).paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_title = p1.add_run(config.report_title + "\n")
    r_title.bold = True
    r_title.font.size = Pt(10.5)
    r_title.font.color.rgb = white_rgb
    r_dt = p1.add_run(f"Date: {config.report_date} · Acc: {acc}")
    r_dt.font.size = Pt(8.5)
    r_dt.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(2)
    sp.paragraph_format.space_after = Pt(3)

    # 2. Demographics Table
    if config.include_demographics:
        pat_name = study.patient_name if study else "N/A"
        pat_id = study.patient_id if study else "N/A"
        sex_age = " / ".join(p for p in ((study.patient_sex if study else ""), (study.patient_age if study else "")) if p) or "N/A"
        study_date = study.study_date if study and study.study_date else "N/A"
        study_desc = study.study_description if study and study.study_description else "N/A"
        scanner = study.manufacturer_model if study and study.manufacturer_model else "DICOM"
        modality = series_list[0].modality if series_list else "MR"

        demo_data = [
            ("Patient Name:", pat_name, "Patient ID:", pat_id),
            ("Sex / Age:", sex_age, "Study Date:", study_date),
            ("Examination:", study_desc, "Modality / Scanner:", f"{modality} · {scanner}"),
            ("Referring Physician:", config.referring_physician, "Reporting Radiologist:", config.radiologist_name),
        ]
        dtbl = doc.add_table(rows=len(demo_data), cols=4)
        dtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _docx_set_table_borders(dtbl)
        widths = [usable_mm * 0.19, usable_mm * 0.31, usable_mm * 0.21, usable_mm * 0.29]
        for r_idx, row_vals in enumerate(demo_data):
            for c_idx, val in enumerate(row_vals):
                cell = dtbl.cell(r_idx, c_idx)
                cell.width = Mm(widths[c_idx])
                _docx_set_cell_bg(cell, "F4F7FB")
                _docx_set_cell_margins(cell, 55, 55, 85, 85)
                cp = cell.paragraphs[0]
                cp.paragraph_format.space_after = Pt(0)
                run = cp.add_run(val)
                run.font.size = Pt(8.5)
                if c_idx in (0, 2):
                    run.bold = True

    # 3. Clinical Indication
    if config.clinical_indication.strip():
        _add_section_heading("CLINICAL INDICATION")
        p = doc.add_paragraph(config.clinical_indication.strip())
        p.paragraph_format.space_after = Pt(4)

    # 4. Technique Summary
    if config.include_technique and series_list:
        _add_section_heading("TECHNIQUE & ACQUISITION SUMMARY")
        for line in _build_technique_lines(series_list):
            p = doc.add_paragraph(f"• {line}")
            p.paragraph_format.space_after = Pt(2)
            p.runs[0].font.size = Pt(9)

    # 5. Key Annotated Images & Slice Findings
    if config.include_figures and figures:
        _add_section_heading(f"KEY ANNOTATED IMAGES & SLICE FINDINGS ({config.grid_layout})")
        rows = _chunk_figures_for_layout(figures, config.grid_layout)
        fig_num = 1
        compact_4up = config.grid_layout == "4-up"

        for cols_per_row, row_figs in rows:
            if cols_per_row == 1:
                fig = row_figs[0]
                card = doc.add_table(rows=1, cols=2)
                card.alignment = WD_TABLE_ALIGNMENT.CENTER
                _docx_set_table_borders(card)
                img_mm = min(usable_mm * 0.54, 100.0)
                c_img, c_txt = card.cell(0, 0), card.cell(0, 1)
                c_img.width = Mm(img_mm + 4.0)
                c_txt.width = Mm(usable_mm - img_mm - 4.0)
                _docx_set_cell_bg(c_img, "000000")
                _docx_set_cell_bg(c_txt, "F4F7FB")
                _docx_set_cell_margins(c_img, 60, 60, 60, 60)
                _docx_set_cell_margins(c_txt, 90, 90, 120, 110)

                ip = c_img.paragraphs[0]
                ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ip.add_run().add_picture(io.BytesIO(fig.png_bytes), width=Mm(img_mm))

                tp = c_txt.paragraphs[0]
                loc_part = f" · Loc {fig.location_text}" if fig.location_text else ""
                r_t = tp.add_run(f"Fig. {fig_num} — Se {fig.series_number}: {fig.series_description}\n")
                r_t.bold = True
                r_t.font.size = Pt(9.5)
                r_t.font.color.rgb = navy_rgb
                r_sub = tp.add_run(f"Slice {fig.slice_index + 1}/{fig.total_slices}{loc_part}\n")
                r_sub.font.size = Pt(8.3)
                r_sub.font.color.rgb = muted_rgb
                if fig.measurements:
                    r_mh = tp.add_run("\nMeasurements:\n")
                    r_mh.bold = True
                    r_mh.font.size = Pt(8.5)
                    for m_txt in fig.measurements:
                        rm = tp.add_run(f"• {m_txt}\n")
                        rm.font.size = Pt(8.3)
                if fig.comment.strip():
                    r_ch = tp.add_run("\nClinician Notes:\n")
                    r_ch.bold = True
                    r_ch.font.size = Pt(8.5)
                    rc = tp.add_run(fig.comment.strip())
                    rc.font.size = Pt(8.5)
                fig_num += 1
            else:
                gtbl = doc.add_table(rows=1, cols=2)
                gtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                _docx_set_table_borders(gtbl)
                cell_mm = usable_mm / 2.0
                img_mm = min(cell_mm - 8.0, 58.0 if compact_4up else 76.0)
                for col_i in range(2):
                    cell = gtbl.cell(0, col_i)
                    cell.width = Mm(cell_mm)
                    _docx_set_cell_margins(cell, 70, 70, 80, 80)
                    if col_i >= len(row_figs):
                        continue
                    fig = row_figs[col_i]
                    _docx_set_cell_bg(cell, "F4F7FB")
                    ip = cell.paragraphs[0]
                    ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    ip.paragraph_format.space_after = Pt(4)
                    ip.add_run().add_picture(io.BytesIO(fig.png_bytes), width=Mm(img_mm))

                    cp = cell.add_paragraph()
                    cp.paragraph_format.space_after = Pt(0)
                    loc_part = f" · Loc {fig.location_text}" if fig.location_text else ""
                    r_t = cp.add_run(f"Fig. {fig_num} — Se {fig.series_number}: {fig.series_description}\n")
                    r_t.bold = True
                    r_t.font.size = Pt(8.5)
                    r_t.font.color.rgb = navy_rgb
                    r_sub = cp.add_run(f"Im {fig.slice_index + 1}/{fig.total_slices}{loc_part}")
                    r_sub.font.size = Pt(8.0)
                    r_sub.font.color.rgb = muted_rgb
                    if fig.measurements:
                        rm = cp.add_run("\n" + "\n".join(f"• {m_txt}" for m_txt in fig.measurements[:4]))
                        rm.font.size = Pt(8.0)
                    if fig.comment.strip():
                        rn = cp.add_run(f"\nNote: {fig.comment.strip()}")
                        rn.font.size = Pt(8.2)
                    fig_num += 1

            gap = doc.add_paragraph()
            gap.paragraph_format.space_before = Pt(0)
            gap.paragraph_format.space_after = Pt(4)

    # 6. Quantitative Measurements Summary Table
    if config.include_measurements_table and measurements:
        _add_section_heading("QUANTITATIVE MEASUREMENTS & ROI SUMMARY")
        ser_lookup = {s.series_instance_uid: f"Se {s.series_number}" for s in series_list}
        mtbl = doc.add_table(rows=len(measurements) + 1, cols=5)
        mtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _docx_set_table_borders(mtbl)
        m_widths = [usable_mm * 0.16, usable_mm * 0.12, usable_mm * 0.10, usable_mm * 0.18, usable_mm * 0.44]
        headers = ("Type", "Series", "Slice", "Label", "Measured Value / Statistics")
        for c_i, htxt in enumerate(headers):
            cell = mtbl.cell(0, c_i)
            cell.width = Mm(m_widths[c_i])
            _docx_set_cell_bg(cell, "0F2C59")
            _docx_set_cell_margins(cell, 60, 60, 75, 75)
            r = cell.paragraphs[0].add_run(htxt)
            r.bold = True
            r.font.size = Pt(8.3)
            r.font.color.rgb = white_rgb

        for r_i, m in enumerate(measurements, start=1):
            vals = (
                m.kind.value.replace("_", " ").title(),
                ser_lookup.get(m.series_uid, "—"),
                f"Im {m.slice_index + 1}",
                m.label or "—",
                m.summary_text.replace("\n", " · "),
            )
            bg = "F4F7FB" if r_i % 2 == 0 else "FFFFFF"
            for c_i, val in enumerate(vals):
                cell = mtbl.cell(r_i, c_i)
                cell.width = Mm(m_widths[c_i])
                _docx_set_cell_bg(cell, bg)
                _docx_set_cell_margins(cell, 50, 50, 75, 75)
                r = cell.paragraphs[0].add_run(val)
                r.font.size = Pt(8.2)

    # 7. Optional ML Findings Section
    if config.include_ml_summary and detection_output is not None and detection_output.findings:
        _add_section_heading(f"COMPUTER-AIDED DETECTION SUMMARY ({detection_output.detector_name})")
        dp = doc.add_paragraph("Clinical Notice: Automated ML findings are provided as a screening aid only and must be verified by a qualified radiologist.")
        dp.runs[0].italic = True
        dp.runs[0].font.size = Pt(8.2)
        dp.runs[0].font.color.rgb = muted_rgb

        mltbl = doc.add_table(rows=min(len(detection_output.findings), 25) + 1, cols=5)
        mltbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _docx_set_table_borders(mltbl)
        ml_widths = [usable_mm * 0.30, usable_mm * 0.12, usable_mm * 0.16, usable_mm * 0.18, usable_mm * 0.24]
        for c_i, htxt in enumerate(("Finding", "Slice", "Confidence", "Area (mm²)", "Mean / Max")):
            cell = mltbl.cell(0, c_i)
            cell.width = Mm(ml_widths[c_i])
            _docx_set_cell_bg(cell, "334155")
            _docx_set_cell_margins(cell, 55, 55, 75, 75)
            r = cell.paragraphs[0].add_run(htxt)
            r.bold = True
            r.font.size = Pt(8.3)
            r.font.color.rgb = white_rgb
        for r_i, f in enumerate(detection_output.findings[:25], start=1):
            vals = (f.label, f"Im {f.slice_index + 1}", f"{f.confidence * 100:.0f}%", f"{f.area_mm2:.1f}", f"{f.mean_intensity:.1f} / {f.max_intensity:.1f}")
            for c_i, val in enumerate(vals):
                cell = mltbl.cell(r_i, c_i)
                cell.width = Mm(ml_widths[c_i])
                _docx_set_cell_margins(cell, 45, 45, 75, 75)
                r = cell.paragraphs[0].add_run(val)
                r.font.size = Pt(8.2)

    # 8. Impression
    if config.impression.strip():
        _add_section_heading("IMPRESSION / CONCLUSION")
        itbl = doc.add_table(rows=1, cols=1)
        itbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _docx_set_table_borders(itbl, color="007ACC", sz="6")
        icell = itbl.cell(0, 0)
        icell.width = Mm(usable_mm)
        _docx_set_cell_bg(icell, "F4F7FB")
        _docx_set_cell_margins(icell, 90, 90, 120, 120)
        r = icell.paragraphs[0].add_run(config.impression.strip())
        r.font.size = Pt(9.5)

    # 9. Signature Block
    if config.include_signature:
        sp2 = doc.add_paragraph()
        sp2.paragraph_format.space_before = Pt(10)
        sp2.paragraph_format.space_after = Pt(2)
        r1 = sp2.add_run("Electronically Signed By: ")
        r1.bold = True
        sp2.add_run(f"{config.radiologist_name}     |     Date: {config.report_date}")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_file))
    return out_file
