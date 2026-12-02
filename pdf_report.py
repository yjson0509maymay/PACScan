from __future__ import annotations

import base64
import io
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#03143C")
BLUE = colors.HexColor("#1678E8")
LIGHT_BLUE = colors.HexColor("#EAF3FF")
LINE = colors.HexColor("#B9CCE3")
TEXT = colors.HexColor("#172033")
MUTED = colors.HexColor("#5D6C80")
FONT_NAME = "PACScanNotoSansKR"


def _register_font(font_path: Path) -> None:
    if FONT_NAME not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT_NAME, str(font_path)))


def _image_bytes(source: str | Path) -> bytes:
    if isinstance(source, Path):
        return source.read_bytes()
    if source.startswith("data:"):
        return base64.b64decode(source.split(",", 1)[1])
    return Path(source).read_bytes()


class ProbabilityBar(Flowable):
    def __init__(self, label: str, value: int, color: colors.Color, width: float = 165 * mm):
        super().__init__()
        self.label = label
        self.value = value
        self.bar_color = color
        self.width = width
        self.height = 10 * mm

    def draw(self) -> None:
        canvas = self.canv
        canvas.setFont(FONT_NAME, 10)
        canvas.setFillColor(TEXT)
        canvas.drawString(0, 5.2 * mm, self.label)
        canvas.setFillColor(colors.HexColor("#EDF1F6"))
        canvas.roundRect(34 * mm, 5.4 * mm, 115 * mm, 3.2 * mm, 1.6 * mm, fill=1, stroke=0)
        canvas.setFillColor(self.bar_color)
        canvas.roundRect(
            34 * mm,
            5.4 * mm,
            115 * mm * self.value / 100,
            3.2 * mm,
            1.6 * mm,
            fill=1,
            stroke=0,
        )
        canvas.setFont(FONT_NAME, 11)
        canvas.drawRightString(self.width, 5.2 * mm, f"{self.value}%")


def generate_xai_pdf(
    *,
    result,
    original_src: str,
    prep: dict,
    patient_id: str,
    patient: dict,
    exam_date: str,
    generated_at: str,
    app_version: str,
    assets_dir: Path,
    heatmap_src: str | None = None,
    model_connected: bool = False,
    is_ensemble: bool = False,
) -> bytes:
    _register_font(assets_dir / "fonts" / "NotoSansKR-VF.ttf")
    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=15 * mm,
        title=f"ParkinsLens XAI Reading Result - {patient_id}",
        author="ParkinsLens",
    )
    styles = getSampleStyleSheet()
    normal = ParagraphStyle(
        "KoreanNormal",
        parent=styles["Normal"],
        fontName=FONT_NAME,
        fontSize=9.5,
        leading=15,
        textColor=TEXT,
        wordWrap="CJK",
    )
    small = ParagraphStyle(
        "KoreanSmall",
        parent=normal,
        fontSize=8,
        leading=12,
        textColor=MUTED,
    )
    section = ParagraphStyle(
        "KoreanSection",
        parent=normal,
        fontSize=14,
        leading=19,
        textColor=NAVY,
        spaceAfter=7,
    )
    title = ParagraphStyle(
        "KoreanTitle",
        parent=normal,
        fontSize=22,
        leading=28,
        textColor=colors.white,
    )
    center = ParagraphStyle("KoreanCenter", parent=normal, alignment=TA_CENTER)
    right = ParagraphStyle("KoreanRight", parent=small, alignment=TA_RIGHT)

    logo = Image(io.BytesIO(_image_bytes(assets_dir / "logo.png")), width=31 * mm, height=31 * mm)
    header = Table(
        [[Paragraph("<b>ParkinsLens XAI</b><br/><font size='13'>Analysis Report</font>", title), logo]],
        colWidths=[145 * mm, 31 * mm],
        rowHeights=[35 * mm],
    )
    header.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (0, 0), 10 * mm),
                ("RIGHTPADDING", (-1, 0), (-1, 0), 2 * mm),
                ("BOX", (0, 0), (-1, -1), 0.8, BLUE),
            ]
        )
    )

    patient_table = Table(
        [
            [Paragraph("<b>Patient ID</b>", normal), Paragraph(patient_id, normal)],
            [Paragraph("<b>Exam Date</b>", normal), Paragraph(exam_date, normal)],
            [Paragraph("<b>Exam Type</b>", normal), Paragraph("T2 MRI", normal)],
            [Paragraph("<b>Reading Status</b>", normal), Paragraph("<font color='#076DDE'><b>Auto-generated</b></font>", normal)],
        ],
        colWidths=[34 * mm, 54 * mm],
    )
    patient_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F4F7FB")),
                ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    full_pipeline = prep.get("pipeline_mode") == "local_full"
    pipeline_name = "BRAINTENSOR ref21order_v1" if full_pipeline else "ParkinsLens deployment preprocessing"
    if model_connected and is_ensemble:
        summary_text = (
            "This report was automatically generated from the preprocessing result and "
            "the inference result of a 4-model ensemble (3D-CNN Variant3 + 3D-ResNet + CCA + WOA). "
            "Measurements confirmed that accuracy after applying WOA feature selection dropped below "
            "CCA alone, and this is a research prototype that still falls short of the paper's "
            "reproduction target accuracy (93.41%); final reading and diagnosis defer to the "
            "attending specialist's clinical judgment."
        )
        model_line = "<b>Model</b>　3D-CNN(Variant3) + 3D-ResNet + CCA + WOA + M3d-CAM"
        status_line = "<b>Current Status</b>　Model connected · 4-model ensemble inference result"
    elif model_connected:
        summary_text = (
            "This report was automatically generated from the preprocessing result and the "
            "inference result of an actually trained model (Variant3). This is a research "
            "prototype that still falls short of the paper's reproduction target accuracy "
            "(93.41%); final reading and diagnosis defer to the attending specialist's "
            "clinical judgment."
        )
        model_line = "<b>Model</b>　3D-CNN(Variant3) + M3d-CAM"
        status_line = "<b>Current Status</b>　Model connected · real inference result"
    else:
        summary_text = (
            "This report was automatically generated from the preprocessing result and the "
            "current demo AI result. Final reading and diagnosis defer to the attending "
            "specialist's clinical judgment."
        )
        model_line = "<b>Planned model</b>　3D-CNN + 3D-ResNet / multi-view attention"
        status_line = "<b>Current Status</b>　Demo result, model not yet connected"
    model_info = [
        Paragraph("<b>AI-Assisted Reading Summary</b>", section),
        Paragraph(summary_text, normal),
        Spacer(1, 3 * mm),
        Paragraph(f"<b>Preprocessing</b>　{pipeline_name}", normal),
        Paragraph(f"<b>Run ID</b>　{prep.get('run_id', 'Session-only')}", small),
        Paragraph(model_line, normal),
        Paragraph(status_line, normal),
    ]
    top = Table(
        [
            [
                [Paragraph("<b>Patient Info</b>", section), patient_table],
                model_info,
            ]
        ],
        colWidths=[91 * mm, 85 * mm],
    )
    top.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, LINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )

    original = Image(io.BytesIO(_image_bytes(original_src)), width=78 * mm, height=67 * mm, kind="proportional")
    heatmap_source = heatmap_src if heatmap_src else (assets_dir / "sample_t2_mri.png")
    heatmap = Image(
        io.BytesIO(_image_bytes(heatmap_source)),
        width=78 * mm,
        height=67 * mm,
        kind="proportional",
    )
    heatmap_caption = (
        "M3d-CAM within the substantia nigra ROI, overlaid on the image after Min-Max normalization and before resizing"
        if model_connected else "AI Analysis Result (demo heatmap)"
    )
    image_table = Table(
        [
            [Paragraph("<b>Original MRI (T2)</b>", center), Paragraph(f"<b>{heatmap_caption}</b>", center)],
            [original, heatmap],
        ],
        colWidths=[88 * mm, 88 * mm],
    )
    image_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BLUE),
                ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, LINE),
                ("ALIGN", (0, 1), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )

    story = [
        header,
        Spacer(1, 5 * mm),
        top,
        Spacer(1, 5 * mm),
        Paragraph("<b>XAI Visualization</b>　<font size='9'>(M3d-CAM)</font>", section),
        image_table,
        PageBreak(),
        Paragraph("<b>AI Diagnosis Probability Summary</b>", section),
        ProbabilityBar("Control", result.normal, colors.HexColor("#1556C0")),
        ProbabilityBar("Prodromal", result.prodromal, colors.HexColor("#FF8C00")),
        ProbabilityBar("PD", result.pd, colors.HexColor("#E91D2B")),
        Spacer(1, 7 * mm),
        Paragraph("<b>Key Reading Summary</b>", section),
        Table(
            [
                [Paragraph("1", center), Paragraph(result.finding, normal)],
                [Paragraph("2", center), Paragraph(f"The probability of Parkinson's disease was analyzed at {result.pd}%.", normal)],
                [Paragraph("3", center), Paragraph("A specialist should make the final judgment, taking clinical symptoms and additional tests into account.", normal)],
            ],
            colWidths=[12 * mm, 164 * mm],
            style=[
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),
                ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ],
        ),
        Spacer(1, 8 * mm),
        Paragraph("<b>Basis for Judgment</b>", section),
        Paragraph(result.rationale, normal),
        Spacer(1, 10 * mm),
        Table(
            [
                [Paragraph(f"<b>Generated at</b>　{generated_at}", normal), Paragraph("Attending physician's signature　________________", right)],
                [Paragraph(f"ParkinsLens v{app_version}", small), Paragraph("AI-assisted result - not for clinical diagnosis", right)],
            ],
            colWidths=[88 * mm, 88 * mm],
            style=[
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, NAVY),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ],
        ),
    ]
    document.build(story)
    return output.getvalue()
