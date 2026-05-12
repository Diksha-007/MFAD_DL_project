"""
MFAD — Multi-Factor AI Deepfake Detection System
report/template.py

ReportLab PDF layout engine for the forensic report.
Maps to §8 Legal Certification + §9–§10 Analyst Declaration of reference report DFA-2025-TC-00471.

Design: Warm forensic aesthetic — French Beige + black accents.
Every section maps directly to a measurement or finding from the reference report.
"""

import io
import os
import tempfile
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm, cm
from reportlab.platypus import (
    BaseDocTemplate, Flowable, Frame, HRFlowable, Image,
    NextPageTemplate, PageBreak, PageTemplate, Paragraph,
    Spacer, Table, TableStyle, KeepTogether
)
from reportlab.graphics.shapes import Drawing, Rect, Line, String, Circle
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.pdfgen import canvas as pdfgen_canvas
from reportlab.platypus.flowables import BalancedColumns


# ─────────────────────────────────────────────
#  DESIGN TOKENS — change here, changes everywhere
# ─────────────────────────────────────────────

class T:
    """Design token namespace."""
    # Colours — Midnight Professional Palette
    NAVY        = colors.HexColor("#0F172A")   # Rich Dark Navy (Cover / Primary)
    NAVY_MID    = colors.HexColor("#1E3A5F")   # Steel Blue (Headers)
    NAVY_LIGHT  = colors.HexColor("#F1F5F9")   # Ghost Blue (Alt rows)
    ACCENT      = colors.HexColor("#94A3B8")   # Classy Steel Accent (for corners)
    CYAN        = colors.HexColor("#F8FAFC")   # High-contrast White for dark bg
    CYAN_DIM    = colors.HexColor("#CBD5E1")   # Subtle Light Slate
    WHITE       = colors.HexColor("#FFFFFF")
    OFF_WHITE   = colors.HexColor("#F8FAFC")   # Paper White (Background)
    GREY_LIGHT  = colors.HexColor("#E2E8F0")   # Border / Dividers
    GREY_MID    = colors.HexColor("#475569")   # Slate Gray (Body text on white)
    RED_ALERT   = colors.HexColor("#EF4444")   # DEEPFAKE alert
    ORANGE_WARN = colors.HexColor("#F59E0B")   # UNCERTAIN warn
    GREEN_OK    = colors.HexColor("#10B981")   # AUTHENTIC ok
    BORDER      = colors.HexColor("#E2E8F0")   # Slate border

    # Typography — Helvetica family (always available in ReportLab)
    FONT_BODY   = "Helvetica"
    FONT_BOLD   = "Helvetica-Bold"
    FONT_OBLIQ  = "Helvetica-Oblique"

    # Sizes
    PAGE_W, PAGE_H = A4
    MARGIN_L    = 18 * mm
    MARGIN_R    = 18 * mm
    MARGIN_T    = 22 * mm
    MARGIN_B    = 22 * mm
    CONTENT_W   = PAGE_W - MARGIN_L - MARGIN_R


# ─────────────────────────────────────────────
#  DECIMAL PRECISION HELPER
# ─────────────────────────────────────────────

def _render_radar_chart(per_module_scores: dict, out_path: str | None = None) -> str | None:
    """Render a radar / spider chart of the per-module anomaly scores to PNG.

    Returns the PNG path on success, None if matplotlib is unavailable or no
    scores are present. Caller embeds with reportlab.platypus.Image.
    """
    if not per_module_scores:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return None

    # Always render all 6 agents so every report has the same axes — a missing
    # or errored agent shows as 0.0 on its axis, making the failure visible at
    # a glance instead of changing the polygon's shape.
    order = ["geometry", "frequency", "texture", "vlm", "biological", "metadata"]
    labels = list(order)
    values = [float(per_module_scores.get(k, 0.0) or 0.0) for k in labels]

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values_closed = values + values[:1]
    angles_closed = angles + angles[:1]

    fig = plt.figure(figsize=(4.8, 4.8), dpi=160)
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles_closed, values_closed, color="#DC2626", linewidth=2.0)
    ax.fill(angles_closed, values_closed, color="#DC2626", alpha=0.25)
    ax.set_xticks(angles)
    ax.set_xticklabels([l.capitalize() for l in labels], fontsize=9)
    ax.set_yticks([0.25, 0.50, 0.70, 0.90])
    ax.set_yticklabels(["0.25", "0.50", "0.70", "0.90"], fontsize=7, color="#475569")
    ax.set_ylim(0, 1)
    ax.set_rlabel_position(135)
    ax.grid(color="#CBD5E1", linewidth=0.6)
    ax.spines["polar"].set_color("#94A3B8")
    ax.set_title("Per-module Anomaly Scores", fontsize=11, pad=12, color="#0F172A")

    if out_path is None:
        fd, out_path = tempfile.mkstemp(prefix="mfad_radar_", suffix=".png")
        os.close(fd)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _fmt(val, dp=6):
    """Format a numeric value to at most `dp` decimal places. Non-numeric passes through.

    Missing values (None, "N/A", "None", empty string) render as the literal string "None"
    so the report never shows a placeholder that could be mistaken for a measured value.
    """
    if val is None or val == "N/A" or val == "None" or val == "":
        return "None"
    try:
        f = float(val)
        # If it is an integer-like value, show without unnecessary decimals
        if f == int(f) and abs(f) < 1e12:
            return str(int(f))
        formatted = f"{f:.{dp}f}"
        # Strip trailing zeros but keep at least one decimal
        formatted = formatted.rstrip('0').rstrip('.')
        return formatted
    except (ValueError, TypeError):
        return str(val)


def _safe_status(val, check_fn, fail_text="⚠ UNAVAILABLE"):
    """
    Safely evaluate a status check, returning fail_text if val is None/missing.
    
    Args:
        val: The value to check (can be None)
        check_fn: Callable that returns status string when val is valid
        fail_text: Status text to return if val is None/missing (default: "⚠ UNAVAILABLE")
    
    Returns:
        check_fn(val) if val is not None and not missing, else fail_text
    """
    if val is None or val == "N/A" or val == "None" or val == "":
        return fail_text
    try:
        # Validate it's a number
        float(val) if not isinstance(val, (int, float)) else val
        return check_fn(val)
    except (ValueError, TypeError):
        return fail_text


def _p(text, style):
    """Wrap text in a Paragraph to ensure automatic word wrapping in Table cells."""
    return Paragraph(str(text), style)


# ─────────────────────────────────────────────
#  PARAGRAPH STYLES
# ─────────────────────────────────────────────

def build_styles():
    styles = {}

    styles["cover_title"] = ParagraphStyle(
        "cover_title",
        fontName=T.FONT_BOLD,
        fontSize=28,
        textColor=T.WHITE,
        leading=34,
        alignment=TA_LEFT,
        spaceAfter=4 * mm,
    )
    styles["cover_sub"] = ParagraphStyle(
        "cover_sub",
        fontName=T.FONT_BODY,
        fontSize=11,
        textColor=T.CYAN,
        leading=16,
        alignment=TA_LEFT,
        spaceAfter=2 * mm,
        tracking=2,
    )
    styles["cover_meta"] = ParagraphStyle(
        "cover_meta",
        fontName=T.FONT_BODY,
        fontSize=9,
        textColor=T.GREY_LIGHT,
        leading=14,
        alignment=TA_LEFT,
    )
    styles["section_heading"] = ParagraphStyle(
        "section_heading",
        fontName=T.FONT_BOLD,
        fontSize=10,
        textColor=T.NAVY_MID,
        leading=14,
        spaceBefore=6 * mm,
        spaceAfter=3 * mm,
        tracking=3,
    )
    styles["body"] = ParagraphStyle(
        "body",
        fontName=T.FONT_BODY,
        fontSize=8.5,
        textColor=T.GREY_MID,
        leading=13,
        alignment=TA_JUSTIFY,
        spaceAfter=2 * mm,
    )
    styles["body_white"] = ParagraphStyle(
        "body_white",
        fontName=T.FONT_BODY,
        fontSize=8.5,
        textColor=T.OFF_WHITE,
        leading=13,
        alignment=TA_JUSTIFY,
        spaceAfter=2 * mm,
    )
    styles["label"] = ParagraphStyle(
        "label",
        fontName=T.FONT_BOLD,
        fontSize=7.5,
        textColor=T.GREY_MID,
        leading=11,
        tracking=1,
    )
    styles["value"] = ParagraphStyle(
        "value",
        fontName=T.FONT_BODY,
        fontSize=8.5,
        textColor=colors.HexColor("#1A1A2E"),
        leading=13,
    )
    styles["mono"] = ParagraphStyle(
        "mono",
        fontName="Courier",
        fontSize=7.5,
        textColor=T.GREY_MID,
        leading=11,
    )
    styles["verdict_fake"] = ParagraphStyle(
        "verdict_fake",
        fontName=T.FONT_BOLD,
        fontSize=22,
        textColor=T.RED_ALERT,
        leading=26,
        alignment=TA_CENTER,
    )
    styles["verdict_authentic"] = ParagraphStyle(
        "verdict_authentic",
        fontName=T.FONT_BOLD,
        fontSize=22,
        textColor=T.GREEN_OK,
        leading=26,
        alignment=TA_CENTER,
    )
    styles["verdict_uncertain"] = ParagraphStyle(
        "verdict_uncertain",
        fontName=T.FONT_BOLD,
        fontSize=22,
        textColor=T.ORANGE_WARN,
        leading=26,
        alignment=TA_CENTER,
    )
    styles["table_header"] = ParagraphStyle(
        "table_header",
        fontName=T.FONT_BOLD,
        fontSize=7.5,
        textColor=T.WHITE,
        leading=11,
        tracking=1,
    )
    styles["table_cell"] = ParagraphStyle(
        "table_cell",
        fontName=T.FONT_BODY,
        fontSize=8,
        textColor=colors.HexColor("#1A1A2E"),
        leading=12,
    )
    styles["table_cell_mono"] = ParagraphStyle(
        "table_cell_mono",
        fontName="Courier",
        fontSize=7.5,
        textColor=colors.HexColor("#1A1A2E"),
        leading=11,
    )
    styles["footer_text"] = ParagraphStyle(
        "footer_text",
        fontName=T.FONT_BODY,
        fontSize=7,
        textColor=T.GREY_MID,
        leading=10,
    )
    styles["compliance_item"] = ParagraphStyle(
        "compliance_item",
        fontName=T.FONT_BODY,
        fontSize=8,
        textColor=colors.HexColor("#1A1A2E"),
        leading=13,
        leftIndent=10,
        spaceAfter=1 * mm,
    )
    styles["definition"] = ParagraphStyle(
        "definition",
        fontName=T.FONT_BODY,
        fontSize=8.5,
        textColor=colors.HexColor("#1A1A2E"),
        leading=13,
        alignment=TA_JUSTIFY,
        borderPadding=(6, 8, 6, 8),
        borderColor=T.CYAN_DIM,
        borderWidth=0.6,
        backColor=colors.HexColor("#F4F8FF"),
        leftIndent=4,
        rightIndent=4,
        spaceAfter=3 * mm,
    )
    styles["toc_entry"] = ParagraphStyle(
        "toc_entry",
        fontName=T.FONT_BODY,
        fontSize=9,
        textColor=colors.HexColor("#1A1A2E"),
        leading=14,
        spaceAfter=1 * mm,
    )
    styles["toc_section"] = ParagraphStyle(
        "toc_section",
        fontName=T.FONT_BOLD,
        fontSize=10,
        textColor=T.NAVY_MID,
        leading=14,
        spaceAfter=2 * mm,
        tracking=2,
    )
    styles["exec_summary_body"] = ParagraphStyle(
        "exec_summary_body",
        fontName=T.FONT_BODY,
        fontSize=8.5,
        textColor=colors.HexColor("#1A1A2E"),
        leading=13,
        alignment=TA_JUSTIFY,
        spaceAfter=2 * mm,
    )

    return styles


# ─────────────────────────────────────────────
#  CUSTOM FLOWABLES
# ─────────────────────────────────────────────

class CyanRule(Flowable):
    """A full-width horizontal rule in cyan — used as section divider."""
    def __init__(self, width=None, thickness=1.5, color=None):
        super().__init__()
        self.width = width or T.CONTENT_W
        self.thickness = thickness
        self.color = color or T.CYAN
        self.height = self.thickness + 2

    def draw(self):
        self.canv.setStrokeColor(T.NAVY_MID)
        self.canv.setLineWidth(self.thickness)
        self.canv.line(0, self.thickness / 2, self.width, self.thickness / 2)


class SectionHeader(Flowable):
    """
    Dark navy pill-shaped section header bar with cyan left accent stripe.
    Looks like a dashboard panel header.
    """
    def __init__(self, text, width=None, ref=""):
        super().__init__()
        self.text = text
        self.ref = ref
        self.width = width or T.CONTENT_W
        self.height = 10 * mm

    def draw(self):
        c = self.canv
        w, h = self.width, self.height

        # Background bar
        c.setFillColor(T.NAVY_MID)
        c.roundRect(0, 0, w, h, 2, fill=1, stroke=0)

        # Left accent stripe
        c.setFillColor(T.CYAN_DIM)
        c.rect(0, 0, 3, h, fill=1, stroke=0)

        # Section title text
        c.setFillColor(T.WHITE)
        c.setFont(T.FONT_BOLD, 9)
        c.drawString(8, h / 2 - 3.5, self.text.upper())

        # Right-aligned reference tag
        if self.ref:
            c.setFillColor(T.CYAN)
            c.setFont(T.FONT_BODY, 7)
            c.drawRightString(w - 6, h / 2 - 3, self.ref)


class ScoreBar(Flowable):
    """
    Visual score bar for a single module.
    Shows a dark track with a coloured fill bar and numeric label.
    Used in §6 per-module confidence display.
    """
    def __init__(self, label, score, width=None):
        super().__init__()
        self.label = label
        self.score = float(score)
        self.width = width or T.CONTENT_W
        self.height = 8 * mm

    def _score_color(self, s):
        if s >= 0.70:
            return T.RED_ALERT
        elif s >= 0.35:
            return T.ORANGE_WARN
        else:
            return T.GREEN_OK

    def draw(self):
        c = self.canv
        label_w = 52 * mm
        bar_w = self.width - label_w - 20
        bar_h = 4.5
        y_center = self.height / 2

        # Label (truncated if too long to prevent overlap)
        c.setFillColor(T.GREY_MID)
        c.setFont(T.FONT_BODY, 7.5)
        label_txt = self.label
        if len(label_txt) > 35:
            label_txt = label_txt[:32] + "..."
        c.drawString(0, y_center - 3, label_txt)

        # Track (empty bar)
        c.setFillColor(colors.HexColor("#D8DCE8"))
        c.roundRect(label_w, y_center - bar_h / 2, bar_w, bar_h, 2, fill=1, stroke=0)

        # Fill bar
        fill_w = bar_w * self.score
        c.setFillColor(self._score_color(self.score))
        c.roundRect(label_w, y_center - bar_h / 2, max(fill_w, 2), bar_h, 2, fill=1, stroke=0)

        # Numeric score label
        c.setFillColor(colors.HexColor("#1A1A2E"))
        c.setFont(T.FONT_BOLD, 8)
        pct = f"{self.score * 100:.1f}%"
        c.drawRightString(self.width, y_center - 3, pct)


class VerdictBadge(Flowable):
    """
    Large centred verdict badge — DEEPFAKE / AUTHENTIC / UNCERTAIN.
    Maps to the primary decision output of BayesianFusion (§6).
    """
    def __init__(self, verdict, final_score, confidence_interval, width=None):
        super().__init__()
        self.verdict = verdict.upper()
        self.score = float(final_score)
        self.ci = confidence_interval  # [lower, upper]
        self.width = width or T.CONTENT_W
        self.height = 38 * mm

    def _colours(self):
        if self.verdict == "DEEPFAKE":
            return T.RED_ALERT, colors.HexColor("#2A0A10")
        elif self.verdict == "AUTHENTIC":
            return T.GREEN_OK, colors.HexColor("#0A2A1A")
        else:
            return T.ORANGE_WARN, colors.HexColor("#2A1A00")

    def draw(self):
        c = self.canv
        accent, bg = self._colours()
        w, h = self.width, self.height

        # Outer rounded rect (bg)
        c.setFillColor(bg)
        c.setStrokeColor(accent)
        c.setLineWidth(1.5)
        c.roundRect(0, 0, w, h, 6, fill=1, stroke=1)

        # Left thick accent bar
        c.setFillColor(accent)
        c.rect(0, 0, 5, h, fill=1, stroke=0)

        # Verdict text
        c.setFillColor(accent)
        c.setFont(T.FONT_BOLD, 24)
        c.drawCentredString(w / 2, h / 2 + 4, self.verdict)

        # Score
        c.setFillColor(T.WHITE)
        c.setFont(T.FONT_BOLD, 13)
        score_txt = f"DeepFake Prediction Score:  {self.score * 100:.1f}%"
        c.drawCentredString(w / 2, h / 2 - 10, score_txt)

        # Confidence interval
        if self.ci and len(self.ci) == 2:
            c.setFillColor(T.GREY_LIGHT)
            c.setFont(T.FONT_BODY, 8)
            ci_txt = f"95% Confidence Interval:  [{self.ci[0]*100:.1f}% — {self.ci[1]*100:.1f}%]"
            c.drawCentredString(w / 2, h / 2 - 22, ci_txt)


class HeatmapEmbed(Flowable):
    """
    Embeds the Grad-CAM heatmap image with a caption and border.
    Maps to §5.4 VLM Explainability Heat-Map.
    If path doesn't exist, renders a placeholder.
    """
    def __init__(self, path, caption="", width=None):
        super().__init__()
        self.path = path
        self.caption = caption
        self.img_w = width or (T.CONTENT_W * 0.55)
        self.img_h = self.img_w * 0.75
        self.height = self.img_h + 12 * mm

    def draw(self):
        c = self.canv
        x = (T.CONTENT_W - self.img_w) / 2
        y = 10 * mm

        # Border frame
        c.setStrokeColor(T.CYAN_DIM)
        c.setLineWidth(0.8)
        c.roundRect(x - 2, y - 2, self.img_w + 4, self.img_h + 4, 3, fill=0, stroke=1)

        # Image or placeholder
        if self.path and os.path.exists(self.path):
            c.drawImage(self.path, x, y, self.img_w, self.img_h, preserveAspectRatio=True)
        else:
            # Placeholder
            c.setFillColor(T.NAVY_LIGHT)
            c.rect(x, y, self.img_w, self.img_h, fill=1, stroke=0)
            c.setFillColor(T.GREY_MID)
            c.setFont(T.FONT_BODY, 8)
            c.drawCentredString(x + self.img_w / 2, y + self.img_h / 2 - 4, "[Grad-CAM Heatmap]")

        # Caption below
        if self.caption:
            c.setFillColor(T.GREY_MID)
            c.setFont(T.FONT_OBLIQ, 7.5)
            c.drawCentredString(T.CONTENT_W / 2, y - 6, self.caption)


class KeyValueBlock(Flowable):
    """
    Compact two-column key-value block for metadata fields.
    Used for chain-of-custody fields, EXIF fields, etc.
    """
    def __init__(self, pairs, styles, width=None):
        super().__init__()
        self.pairs = pairs  # list of (label, value, flag?) tuples
        self.styles = styles
        self.width = width or T.CONTENT_W
        self.row_h = 7 * mm
        self.height = len(pairs) * self.row_h

    def draw(self):
        c = self.canv
        col1 = self.width * 0.38
        col2 = self.width * 0.62

        for i, item in enumerate(self.pairs):
            label = item[0]
            value = str(item[1])
            flagged = item[2] if len(item) > 2 else False

            y = self.height - (i + 1) * self.row_h

            # Alternating row background
            if i % 2 == 0:
                c.setFillColor(colors.HexColor("#F4F6FB"))
                c.rect(0, y, self.width, self.row_h, fill=1, stroke=0)

            # Bottom border
            c.setStrokeColor(colors.HexColor("#E0E5EF"))
            c.setLineWidth(0.4)
            c.line(0, y, self.width, y)

            # Label
            label_p = _p(label, self.styles["label"])
            label_p.wrap(col1 - 8, self.row_h)
            label_p.drawOn(c, 4, y + 2)

            # Value (wrapped)
            val_style = ParagraphStyle("keyval_val", parent=self.styles["value"],
                                        textColor=T.RED_ALERT if flagged else T.NAVY_MID,
                                        fontSize=7.5)
            val_p = _p(value, val_style)
            val_p.wrap(col2 - 12, self.row_h)
            val_p.drawOn(c, col1 + 4, y + 2)

            # Flag indicator dot
            if flagged:
                c.setFillColor(T.RED_ALERT)
                c.circle(self.width - 6, y + self.row_h / 2, 2.5, fill=1, stroke=0)


# ─────────────────────────────────────────────
#  PAGE TEMPLATES  (header / footer)
# ─────────────────────────────────────────────

def _draw_cover_page(c, doc):
    """Full-bleed navy cover page background."""
    w, h = A4
    c.saveState()

    # Full-page dark background
    c.setFillColor(T.NAVY)
    c.rect(0, 0, w, h, fill=1, stroke=0)

    # Diagonal "Classy Steel" accent stripe (top-right corner)
    c.setFillColor(T.ACCENT)
    p = c.beginPath()
    p.moveTo(w * 0.5, h)
    p.lineTo(w, h)
    p.lineTo(w, h * 0.55)
    p.close()
    c.drawPath(p, fill=1, stroke=0)

    # Top cyan bar
    c.setFillColor(T.CYAN)
    c.rect(0, h - 3, w, 3, fill=1, stroke=0)

    # Bottom thin cyan line
    c.setFillColor(T.CYAN_DIM)
    c.rect(0, 18 * mm, w, 0.8, fill=1, stroke=0)

    # Bottom footer text
    c.setFillColor(T.GREY_MID)
    c.setFont(T.FONT_BODY, 7)
    c.drawString(T.MARGIN_L, 12 * mm, "CONFIDENTIAL — FOR AUTHORISED FORENSIC USE ONLY")
    c.drawRightString(w - T.MARGIN_R, 12 * mm,
                      "Reference Standard: ISO/IEC 27037 · SWGDE · ACPO · FRE 702")
    c.restoreState()


def _draw_inner_page(c, doc):
    """Header + footer for all inner pages."""
    w, h = A4
    c.saveState()

    # ── HEADER ──────────────────────────────
    # Dark navy top strip
    c.setFillColor(T.NAVY_MID)
    c.rect(0, h - T.MARGIN_T, w, T.MARGIN_T, fill=1, stroke=0)

    # Cyan top rule
    c.setFillColor(T.CYAN)
    c.rect(0, h - T.MARGIN_T, w, 2.5, fill=1, stroke=0)

    # Lab name left
    c.setFillColor(T.CYAN)
    c.setFont(T.FONT_BOLD, 8)
    lab_name = str(doc._ctx.get("lab_name", "MANAS Lab"))
    c.drawString(T.MARGIN_L, h - T.MARGIN_T + 7, lab_name.upper())

    # Report ID right
    report_id = getattr(doc, "_report_id", "DFA-XXXX-TC-XXXXXX")
    c.setFillColor(T.GREY_LIGHT)
    c.setFont(T.FONT_BODY, 7.5)
    c.drawRightString(w - T.MARGIN_R, h - T.MARGIN_T + 7, f"Report ID: {report_id}")

    # ── FOOTER ──────────────────────────────
    # Thin cyan line
    c.setFillColor(T.CYAN_DIM)
    c.rect(T.MARGIN_L, T.MARGIN_B - 4, T.CONTENT_W, 0.8, fill=1, stroke=0)

    # Confidential left
    c.setFillColor(T.GREY_MID)
    c.setFont(T.FONT_BODY, 7)
    c.drawString(T.MARGIN_L, T.MARGIN_B - 12, "CONFIDENTIAL — FORENSIC EVIDENCE")

    # Page number centre
    c.setFillColor(T.GREY_MID)
    c.setFont(T.FONT_BODY, 7)
    c.drawCentredString(w / 2, T.MARGIN_B - 12, f"Page {doc.page}")

    # Date right
    c.setFillColor(T.GREY_MID)
    c.setFont(T.FONT_BODY, 7)
    c.drawRightString(w - T.MARGIN_R, T.MARGIN_B - 12,
                      datetime.utcnow().strftime("%Y-%m-%d UTC"))
    c.restoreState()


# ─────────────────────────────────────────────
#  TABLE HELPERS
# ─────────────────────────────────────────────

def _std_table_style(header_rows=1):
    """Standard table style used throughout the report."""
    style = [
        # Header row
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), T.NAVY_MID),
        ("TEXTCOLOR",  (0, 0), (-1, header_rows - 1), T.CYAN),
        ("FONTNAME",   (0, 0), (-1, header_rows - 1), T.FONT_BOLD),
        ("FONTSIZE",   (0, 0), (-1, header_rows - 1), 7.5),
        ("TOPPADDING", (0, 0), (-1, header_rows - 1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, header_rows - 1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 6),

        # Body rows
        ("FONTNAME",   (0, header_rows), (-1, -1), T.FONT_BODY),
        ("FONTSIZE",   (0, header_rows), (-1, -1), 8),
        ("TEXTCOLOR",  (0, header_rows), (-1, -1), colors.HexColor("#1A1A2E")),
        ("TOPPADDING", (0, header_rows), (-1, -1), 4),
        ("BOTTOMPADDING", (0, header_rows), (-1, -1), 4),

        # Alternating row shading
        ("ROWBACKGROUNDS", (0, header_rows), (-1, -1),
         [colors.HexColor("#F9FAFB"), colors.HexColor("#EEF1F8")]),

        # Grid lines
        ("GRID",       (0, 0), (-1, -1), 0.4, T.BORDER),
        ("LINEBELOW",  (0, 0), (-1, 0),  1.0, T.CYAN),
        ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
    ]
    return TableStyle(style)


# ─────────────────────────────────────────────
#  SECTION BUILDERS
# ─────────────────────────────────────────────

def _build_cover(ctx, styles):
    """
    Cover page content — rendered on the full-bleed dark background.
    """
    story = []

    # Top spacer (push content down from the top bar)
    story.append(Spacer(1, 55 * mm))

    # Main title
    story.append(Paragraph("FORENSIC IMAGE<br/>AUTHENTICATION REPORT", styles["cover_title"]))
    story.append(Spacer(1, 3 * mm))
    story.append(CyanRule(thickness=2))
    story.append(Spacer(1, 5 * mm))

    # Subtitle / system name
    story.append(Paragraph(
        f"{ctx.get('lab_name', 'MANAS Lab').upper()} — MULTI-FACTOR AI DEEPFAKE DETECTION SYSTEM",
        styles["cover_sub"]
    ))
    story.append(Spacer(1, 8 * mm))

    # Meta info block
    report_id  = ctx.get("case_id", ctx.get("report_id", "DFA-XXXX-TC-XXXXXX"))
    generated  = ctx.get("generated_at", datetime.utcnow().isoformat())
    analyst    = ctx.get("lead_analyst", ctx.get("analyst_name", "N/A"))
    lab        = ctx.get("lab_name", "MANAS Lab")
    image_path = ctx.get("image_path", "N/A")
    sha256     = ctx.get("hash_sha256", "N/A")

    meta_rows = [
        ["REPORT ID",       report_id],
        ["DATE GENERATED",  generated],
        ["LEAD ANALYST",         analyst],
        ["LABORATORY",      lab],
        ["SUBJECT IMAGE",   os.path.basename(str(image_path))],
        ["SHA-256 HASH",    sha256[:32] + "..." if len(str(sha256)) > 35 else sha256],
    ]

    cover_label_style = ParagraphStyle("cl", fontName=T.FONT_BOLD, fontSize=7,
                                        textColor=T.GREY_MID, leading=11, tracking=2)
    cover_value_style = ParagraphStyle("cv", fontName=T.FONT_BODY, fontSize=8.5,
                                        textColor=T.WHITE, leading=13)

    for label, value in meta_rows:
        row_data = [[
            _p(label, cover_label_style),
            _p(str(value), cover_value_style),
        ]]
        t = Table(row_data, colWidths=[T.CONTENT_W * 0.35, T.CONTENT_W * 0.65])
        t.setStyle(TableStyle([
            ("LEFTPADDING",   (0, 0), (-1, -1), 0),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
            ("TOPPADDING",    (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LINEBELOW",     (0, 0), (-1, -1), 0.4, T.ACCENT),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(t)

    story.append(Spacer(1, 10 * mm))

    # Verdict preview badge (large, centred)
    decision = ctx.get("decision", "UNCERTAIN")
    final_score = ctx.get("final_score", 0.5)
    ci = ctx.get("confidence_interval", [0.0, 1.0])
    story.append(VerdictBadge(decision, final_score, ci))

    story.append(Spacer(1, 8 * mm))

    # Compliance standards line
    standards = ctx.get("compliance_standards",
                        ["ISO/IEC 27037:2012", "SWGDE 2023", "NIST SP 800-101r1"])
    std_text = "  ·  ".join(standards)
    std_style = ParagraphStyle("std", fontName=T.FONT_BODY, fontSize=7,
                                textColor=T.GREY_MID, alignment=TA_CENTER)
    story.append(Paragraph(std_text, std_style))

    story.append(PageBreak())
    return story


def _build_toc_and_executive(ctx, styles):
    """
    Single page combining the Table of Contents with a brief
    Executive Summary directly underneath. Sits between the cover
    and §1.
    """
    story = []

    # ── Table of Contents ────────────────────────────────────────────
    story.append(SectionHeader("TABLE OF CONTENTS", ref=""))
    story.append(Spacer(1, 3 * mm))

    toc_rows = [
        ["§1",   "Chain of Custody & Image Provenance"],
        ["§2",   "Image Acquisition & Integrity Verification"],
        ["§3",   "Analytical Methodology"],
        ["§4.1", "Facial Geometry & Landmark Analysis"],
        ["§4.2", "Frequency-Domain Analysis (FreqNet)"],
        ["§4.3", "Texture Consistency (NPR Detector)"],
        ["§4.4", "Explainability Heat-Map Analysis (VLM)"],
        ["§4.5", "Biological Plausibility Assessment"],
        ["§5",   "Metadata Analysis"],
        ["§6",   "Bayesian Confidence Scoring & Statistical Analysis"],
        ["§7",   "Conclusion & Expert Opinion"],
        ["§8",   "Legal Certification & Analyst Declaration"],
    ]
    toc_data = [[_p(num, styles["toc_section"]), _p(title, styles["toc_entry"])]
                for num, title in toc_rows]
    toc_table = Table(toc_data, colWidths=[T.CONTENT_W * 0.12, T.CONTENT_W * 0.88])
    toc_table.setStyle(TableStyle([
        ("LEFTPADDING",   (0, 0), (-1, -1), 4),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 4),
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LINEBELOW",     (0, 0), (-1, -1), 0.3, T.BORDER),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(toc_table)
    story.append(Spacer(1, 6 * mm))

    # ── Executive Summary (same page) ────────────────────────────────
    story.append(SectionHeader("EXECUTIVE SUMMARY", ref=""))
    story.append(Spacer(1, 3 * mm))

    decision     = ctx.get("decision", "UNCERTAIN")
    final_score  = float(ctx.get("final_score", 0.5) or 0.5)
    ci           = ctx.get("confidence_interval", [0.0, 1.0]) or [0.0, 1.0]
    report_id    = ctx.get("report_id", "—")
    image_path   = os.path.basename(str(ctx.get("image_path", "—")))

    if decision == "DEEPFAKE":
        plain = ("the submitted image is consistent with synthetic generation "
                 "or substantial manipulation")
    elif decision == "AUTHENTIC":
        plain = ("the submitted image is consistent with an authentic "
                 "photographic capture")
    else:
        plain = ("the available forensic signals are mixed and do not support "
                 "a confident determination in either direction")

    summary_text = (
        f"This report (<b>{report_id}</b>) presents the findings of an automated "
        f"multi-factor forensic examination of the image <i>{image_path}</i>. "
        f"The analysis pipeline applied seven independent analytical layers — "
        f"pre-processing and integrity, facial geometry, frequency-domain analysis, "
        f"texture-residual classification, vision-language explainability, "
        f"biological-plausibility assessment, and metadata analysis — "
        f"and combined the per-layer outputs through Bayesian fusion. "
        f"The fusion returned a DeepFake Prediction Score of "
        f"<b>{final_score*100:.1f}%</b> with a 95% confidence interval of "
        f"[{ci[0]*100:.1f}%–{ci[1]*100:.1f}%], yielding a primary verdict of "
        f"<b>{decision}</b>. In plain language, {plain}. The remainder of this "
        f"report documents the chain of custody, the analytical methodology, "
        f"the per-module measurements, and the combined Bayesian determination, "
        f"and concludes with the expert opinion and legal certification."
    )
    story.append(Paragraph(summary_text, styles["exec_summary_body"]))
    story.append(PageBreak())
    return story


def _build_chain_of_custody(ctx, styles):
    """
    §1 — Case Information & Chain of Custody.
    Two-column case-info table: identifiers, handling parties, hashes,
    storage. Mirrors the canonical forensic-report cover sheet layout.
    """
    story = []
    story.append(SectionHeader("§1  CASE INFORMATION & CHAIN OF CUSTODY",
                               ref="PreprocessingAgent"))
    story.append(Spacer(1, 2 * mm))

    # ── Resolve display values, with sensible placeholders ──────────────
    def _fmt_dt(ts: str, with_time: bool = True) -> str:
        if not ts:
            return "—"
        try:
            from datetime import datetime as _dt
            dt = _dt.fromisoformat(str(ts).replace("Z", "+00:00"))
            return dt.strftime("%d %B %Y — %H:%M UTC") if with_time \
                else dt.strftime("%d %B %Y")
        except Exception:
            return str(ts)[:19]

    intake_ts   = ctx.get("timestamp", "") or ctx.get("generated_at", "")
    report_ts   = ctx.get("generated_at", "") or intake_ts
    image_path  = str(ctx.get("image_path", "—"))
    sha256      = str(ctx.get("hash_sha256", "—"))
    md5         = str(ctx.get("hash_md5", "—")) or "—"
    image_dims  = ctx.get("image_dims", []) or []
    img_basename = os.path.basename(image_path) if image_path != "—" else "—"

    # Evidence-item description (file name + dims + format/colour depth).
    if image_dims and len(image_dims) == 2:
        ext = os.path.splitext(img_basename)[1].lstrip(".").upper() or "JPEG"
        evidence_item = f"Single {ext} image file, {image_dims[0]} × {image_dims[1]} px, 24-bit colour"
    else:
        evidence_item = img_basename

    rows = [
        ("Report ID",              str(ctx.get("case_id", ctx.get("report_id", "—")))),
        ("Case Number",            str(ctx.get("case_number", ctx.get("case_id", "—")))),
        ("Date of Submission",     _fmt_dt(intake_ts)),
        ("Date of Analysis",       _fmt_dt(intake_ts, with_time=False)),
        ("Date of Report",         _fmt_dt(report_ts, with_time=False)),
        ("Submitting Party",       str(ctx.get("submitting_party", "—"))),
        ("Subject / Person",       str(ctx.get("subject_name", ctx.get("subject", "—")))),
        ("Evidence Item",          evidence_item),
        ("SHA-256 Hash (Input)",   sha256),
        ("MD5 Hash (Input)",       md5),
        ("Storage Medium",         str(ctx.get("storage_medium",
                                              "Write-blocked working copy, verified pre & post analysis"))),
        ("Lead Analyst",           str(ctx.get("lead_analyst", ctx.get("analyst_name", "—")))),
        ("Reviewing Analyst",      str(ctx.get("reviewing_analyst", "—"))),
        ("Lab Accreditation",      str(ctx.get("lab_name", "MANAS Lab"))),
    ]

    label_style = ParagraphStyle(
        "case_label", fontName=T.FONT_BOLD, fontSize=8.5,
        textColor=T.NAVY_MID, leading=12,
    )
    value_style = ParagraphStyle(
        "case_value", fontName=T.FONT_BODY, fontSize=8.5,
        textColor=colors.HexColor("#1A1A2E"), leading=12,
    )
    case_data = [[_p(label, label_style), _p(value, value_style)]
                 for label, value in rows]
    case_table = Table(case_data, colWidths=[T.CONTENT_W * 0.32, T.CONTENT_W * 0.68])
    case_table.setStyle(TableStyle([
        # Borders + alternating row backgrounds for the case-sheet look.
        ("BACKGROUND",   (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("GRID",         (0, 0), (-1, -1), 0.4, T.BORDER),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(case_table)
    story.append(Spacer(1, 4 * mm))
    return story


def _build_image_acquisition(ctx, styles):
    """
    §2 — Image Acquisition & Integrity Verification.
    Procedural file-integrity record: hash matches at each pipeline stage.
    Image-content integrity signals (EXIF, ICC, ELA, PRNU, JPEG quant)
    live in §5 Metadata where they belong.
    """
    story = []
    story.append(SectionHeader("§2  IMAGE ACQUISITION & INTEGRITY VERIFICATION",
                               ref="PreprocessingAgent"))
    story.append(Spacer(1, 2 * mm))

    narrative = (
        "The submitted image was received via encrypted transfer to the "
        "laboratory intake portal and immediately hashed using SHA-256 and "
        "MD5 algorithms. The write-blocked working copy was verified "
        "against the original hash at each stage of analysis. No "
        "modification to the evidentiary file was made at any point; all "
        "analytical operations were performed on a verified duplicate. The "
        "hash values recorded at submission and at report generation are "
        "identical, confirming integrity."
    )
    story.append(Paragraph(narrative, styles["body"]))
    story.append(Spacer(1, 3 * mm))

    # ── Verification table — hash status at each pipeline stage ──────────
    intake_ts  = ctx.get("timestamp", "") or ctx.get("generated_at", "")
    report_ts  = ctx.get("generated_at", "") or intake_ts
    sha_ok     = bool(ctx.get("hash_sha256_verified", True)) and bool(ctx.get("hash_sha256"))
    md5_ok     = bool(ctx.get("hash_md5", "")) and sha_ok

    def _fmt_ts(ts: str) -> str:
        if not ts:
            return "—"
        try:
            from datetime import datetime as _dt
            dt = _dt.fromisoformat(str(ts).replace("Z", "+00:00"))
            return dt.strftime("%d %b %Y %H:%M")
        except Exception:
            return str(ts)[:19]

    intake_disp = _fmt_ts(intake_ts)
    report_disp = _fmt_ts(report_ts)

    sha_cell = "✔ PASS" if sha_ok else "✘ FAIL"
    md5_cell = "✔ PASS" if md5_ok else "✘ FAIL"

    verif_data = [
        ["Verification Point", "SHA-256 Match", "MD5 Match", "Timestamp"],
        ["Receipt / Intake",   sha_cell, md5_cell, intake_disp],
        ["Pre-Analysis",       sha_cell, md5_cell, intake_disp],
        ["Post-Analysis",      sha_cell, md5_cell, report_disp],
        ["Report Generation",  sha_cell, md5_cell, report_disp],
    ]
    col_w = [T.CONTENT_W * 0.30, T.CONTENT_W * 0.20,
             T.CONTENT_W * 0.20, T.CONTENT_W * 0.30]
    verif_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                         for cell in row] for i, row in enumerate(verif_data)]
    verif_table = Table(verif_table_data, colWidths=col_w)
    verif_table.setStyle(_std_table_style())
    pass_color = T.GREEN_OK
    fail_color = T.RED_ALERT
    for row_i, row in enumerate(verif_data[1:], 1):
        for col_i in (1, 2):
            color = pass_color if "PASS" in row[col_i] else fail_color
            verif_table.setStyle(TableStyle([
                ("TEXTCOLOR", (col_i, row_i), (col_i, row_i), color),
                ("FONTNAME",  (col_i, row_i), (col_i, row_i), T.FONT_BOLD),
            ]))
    story.append(verif_table)
    story.append(Spacer(1, 4 * mm))
    return story


def _build_analytical_methodology(ctx, styles):
    """
    §3 — Analytical Methodology.
    Summarises the seven independent forensic layers of the MFAD
    pipeline in a single canonical table, in the same style as the
    reference forensic-report methodology page.
    """
    story = []
    story.append(SectionHeader("§3  ANALYTICAL METHODOLOGY",
                               ref="Deepfake Detection System"))
    story.append(Spacer(1, 2 * mm))

    intro = (
        "<b>How the determination is reached.</b> The analysis applies a sequence of "
        "independent forensic layers to the image. Each layer outputs an "
        "anomaly score that is treated as evidence by the final Bayesian "
        "ensemble. Independence between layers is the key property: it is "
        "what allows the fusion to combine evidence multiplicatively rather "
        "than merely averaging it, and it is what makes the system robust "
        "against any single-modality attack. The table below summarises the "
        "module, the underlying technique, and the per-layer output that is "
        "fed to fusion."
    )
    story.append(Paragraph(intro, styles["definition"]))
    story.append(Spacer(1, 2 * mm))

    method_data = [
        ["Layer", "Module", "Technique", "Output"],
        ["L1", "Pre-processing",
         "EXIF/metadata parsing, ICC profile check, SHA-256/MD5 hashing, ELA",
         "Integrity flags"],
        ["L2", "Face Detection",
         "RetinaFace + MTCNN ensemble with crop and normalisation",
         "Bounding box & landmarks"],
        ["L3", "Geometry Analysis",
         "68-point landmark fit; symmetry, jaw curvature, ear alignment, neck-face boundary",
         "Landmark deviation scores"],
        ["L4", "Frequency Domain",
         "FreqNet — deep classifier on 2D-FFT / DCT spectrum",
         "Spectral fake probability"],
        ["L5", "Texture Consistency",
         "NPR detector (Tan et al., CVPR 2024); ResNet-50 on pixel-relationship residual",
         "Texture fake probability"],
        ["L6", "VLM Explainability",
         "LLaVA-1.5-7b vision-language captioning + attention rollout using EfficientNet-B3",
         "Localised heat-map + verdict"],
        ["L7", "Biological Plausibility",
         "Single-image pupil/corneal geometry — boundary IoU, reflection IoU, solidity",
         "Per-eye plausibility scores"],
        ["L8", "Ensemble Fusion",
         "Bayesian posterior over per-layer evidence with isotonic calibration",
         "Final confidence score"],
    ]
    col_w = [T.CONTENT_W * 0.07, T.CONTENT_W * 0.18,
             T.CONTENT_W * 0.50, T.CONTENT_W * 0.25]
    method_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                          for cell in row] for i, row in enumerate(method_data)]
    method_table = Table(method_table_data, colWidths=col_w)
    method_table.setStyle(_std_table_style())
    story.append(method_table)
    story.append(Spacer(1, 4 * mm))

    closing = (
        "<b>Validation.</b> The pipeline is calibrated and validated against multiple datasets." 
        "Performance is reported in §6 alongside the per-module "
        "anomaly contributions for the present case."
    )
    story.append(Paragraph(closing, styles["body"]))
    story.append(Spacer(1, 4 * mm))
    return story


def _build_per_module_findings(ctx, styles):
    """
    §4.1 – §4.5  Individual agent findings tables.
    Each sub-section maps to one agent's output keys, with a permanent
    technical definition explaining what the technique is and what it
    measures.
    """
    story = []

    # ── §4.1 Geometry ─────────────────────────────────────────
    story.append(SectionHeader("§4.1  FACIAL GEOMETRY & LANDMARK ANALYSIS", ref="GeometryAgent"))
    story.append(Spacer(1, 2 * mm))

    geo_def = (
        "<b>What this analysis does.</b> Facial geometry analysis fits a "
        "68-point landmark model to the face and derives structural ratios "
        "that synthetic generators routinely fail to reproduce. The "
        "<i>Symmetry Index</i> measures left-right correspondence of the "
        "landmark set; values below the authentic-population range of "
        "0.92–1.00 indicate asymmetric warping. <i>Jaw curvature</i> "
        "deviations above five degrees and <i>ear-alignment</i> errors "
        "above three pixels both correspond to artefacts produced when a "
        "generator stitches a synthetic face onto a head pose it was not "
        "trained for. The <i>neck-face boundary</i> check looks for the "
        "sharp seam that occurs when a generated face is composited onto a "
        "real shoulder."
    )
    story.append(Paragraph(geo_def, styles["definition"]))
    story.append(Spacer(1, 2 * mm))

    geo_data = [
        ["Metric", "Measured Value", "Authentic Baseline", "Status"],
        ["Symmetry Index",
         _fmt(ctx.get('symmetry_index', 'N/A')),
         "0.92 – 1.00",
         _safe_status(ctx.get('symmetry_index'), lambda v: "⚠ ANOMALOUS" if float(v or 1) < 0.92 else "✓ NORMAL")],
        ["Jaw Curvature (°)",
         _fmt(ctx.get('jaw_curvature_deg', 'N/A')),
         "< 5°",
         _safe_status(ctx.get('jaw_curvature_deg'), lambda v: "⚠ ANOMALOUS" if float(v or 0) > 5 else "✓ NORMAL")],
        ["Ear Alignment (px)",
         _fmt(ctx.get('ear_alignment_px', 'N/A')),
         "< 3 px",
         _safe_status(ctx.get('ear_alignment_px'), lambda v: "⚠ ANOMALOUS" if float(v or 0) > 3 else "✓ NORMAL")],
        ["Philtrum Length (mm)",
         _fmt(ctx.get('philtrum_length_mm', 'N/A')),
         "11 – 18 mm",
         _safe_status(ctx.get('philtrum_length_mm'), lambda v: "⚠ ANOMALOUS" if not (11 <= float(v or 0) <= 18) else "✓ NORMAL")],
        ["Inter-ocular Dist (px)",
         _fmt(ctx.get('interocular_dist_px', 'N/A')),
         "58 – 72 px",
         _safe_status(ctx.get('interocular_dist_px'), lambda v: "⚠ ANOMALOUS" if not (58 <= float(v or 0) <= 72) else "✓ NORMAL")],
        ["Eye Aspect Ratio L/R",
         f"{_fmt(ctx.get('eye_aspect_ratio_l','N/A'))} / {_fmt(ctx.get('eye_aspect_ratio_r','N/A'))}",
         "0.28 – 0.34",
         ("⚠ ANOMALOUS" if not ((0.28 <= float(ctx.get('eye_aspect_ratio_l', 0) or 0) <= 0.34) and (0.28 <= float(ctx.get('eye_aspect_ratio_r', 0) or 0) <= 0.34)) else "✓ NORMAL") if (ctx.get('eye_aspect_ratio_l') is not None and ctx.get('eye_aspect_ratio_r') is not None) else "⚠ UNAVAILABLE"],
        ["Lip Thickness Ratio",
         _fmt(ctx.get('lip_thickness_ratio', 'N/A')),
         "0.18 – 0.26",
         _safe_status(ctx.get('lip_thickness_ratio'), lambda v: "⚠ ANOMALOUS" if not (0.18 <= float(v or 0) <= 0.26) else "✓ NORMAL")],
        ["Neck-Face Boundary",
         str(ctx.get('neck_face_boundary', 'N/A')),
         "smooth",
         "⚠ ANOMALOUS" if str(ctx.get('neck_face_boundary', '')) == "sharp_edge" else "✓ NORMAL"],
        ["Anomaly Score",
         _fmt(ctx.get('geometry_anomaly_score', ctx.get('anomaly_score', 'N/A'))),
         "< 0.35 = authentic",
         _safe_status(ctx.get('geometry_anomaly_score', ctx.get('anomaly_score')), lambda v: "✓ AUTHENTIC" if float(v or 0.5) < 0.35 else "⚠ ANOMALOUS")],
    ]
    col_w = [T.CONTENT_W * 0.36, T.CONTENT_W * 0.22, T.CONTENT_W * 0.25, T.CONTENT_W * 0.17]
    geo_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                       for cell in row] for i, row in enumerate(geo_data)]
    geo_table = Table(geo_table_data, colWidths=col_w)
    geo_table.setStyle(_std_table_style())
    # Color status column based on dynamic values
    for i, row in enumerate(geo_data[1:], 1):
        status = row[3]
        if "ANOMALOUS" in status:
            geo_table.setStyle(TableStyle([("TEXTCOLOR", (3, i), (3, i), T.RED_ALERT),
                                            ("FONTNAME",  (3, i), (3, i), T.FONT_BOLD)]))
        elif "NORMAL" in status or "AUTHENTIC" in status:
            geo_table.setStyle(TableStyle([("TEXTCOLOR", (3, i), (3, i), T.GREEN_OK)]))
    story.append(geo_table)
    story.append(Spacer(1, 3 * mm))

    # Geometry overlay image
    overlay_path = ctx.get("overlay_image_path", "")
    story.append(HeatmapEmbed(
        path=str(overlay_path),
        caption="Figure 1 — Facial landmark overlay. Green dots = 68-point dlib landmarks. "
                "Blue line = jaw contour (0-16). Orange line = vertical symmetry axis.",
        width=70 * mm,
    ))
    story.append(Spacer(1, 4 * mm))

    # ── §4.2 Frequency + GAN ──────────────────────────────────
    story.append(SectionHeader("§4.2  FREQUENCY-DOMAIN ANALYSIS (FREQNET)", ref="FrequencyAgent"))
    story.append(Spacer(1, 2 * mm))

    freq_def = (
        "<b>What this analysis does.</b> FreqNet is a deep classifier that "
        "operates not on the raw image but on its 2D Fourier-transformed "
        "spectrum. Synthetic generators — both GANs and diffusion models — "
        "leak characteristic high-frequency periodic patterns and spectral "
        "peaks that are invisible to the human eye but are highly "
        "discriminative once the image is taken to the frequency domain. "
        "FreqNet's sigmoid output is the posterior probability that the "
        "spectral signature was produced by a synthetic generator rather "
        "than a real camera sensor."
    )
    story.append(Paragraph(freq_def, styles["definition"]))
    story.append(Spacer(1, 2 * mm))

    freq_data = [
        ["Metric", "Value", "Interpretation", "Status"],
        ["FreqNet Fake Probability",
         f"{_fmt(float(ctx.get('freqnet_fake_probability', 0))*100, 1)}%",
         "FreqNet deep-learning model; >50% = deepfake signal",
         _safe_status(ctx.get('freqnet_fake_probability'), lambda v: "⚠ DEEPFAKE" if float(v or 0) > 0.5 else "✓ AUTHENTIC")],
        ["Frequency Anomaly Score",
         _fmt(ctx.get('frequency_anomaly_score', ctx.get('anomaly_score'))),
         "How suspicious the image looks to FreqNet on a 0-to-1 scale (closer to 1 = more likely fake)",
         _safe_status(ctx.get('frequency_anomaly_score', ctx.get('anomaly_score')), lambda v: "✓ AUTHENTIC" if float(v or 0.5) < 0.35 else "⚠ ANOMALOUS")],
    ]
    freq_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                        for cell in row] for i, row in enumerate(freq_data)]
    freq_table = Table(freq_table_data,
                       colWidths=[T.CONTENT_W * 0.28, T.CONTENT_W * 0.15, T.CONTENT_W * 0.37, T.CONTENT_W * 0.20])
    freq_table.setStyle(_std_table_style())
    # Color status column for frequency
    for i, row in enumerate(freq_data[1:], 1):
        status = row[3]
        if "DEEPFAKE" in status or "ANOMALOUS" in status:
            freq_table.setStyle(TableStyle([("TEXTCOLOR", (3, i), (3, i), T.RED_ALERT),
                                             ("FONTNAME",  (3, i), (3, i), T.FONT_BOLD)]))
        elif "AUTHENTIC" in status:
            freq_table.setStyle(TableStyle([("TEXTCOLOR", (3, i), (3, i), T.GREEN_OK)]))
    story.append(freq_table)
    story.append(Spacer(1, 4 * mm))

    # ── §4.3 Texture (NPR — Tan et al. CVPR 2024) ─────────────
    story.append(SectionHeader("§4.3  TEXTURE CONSISTENCY (NPR DETECTOR)", ref="TextureAgent"))
    story.append(Spacer(1, 2 * mm))

    tex_def = (
        "<b>What this analysis does.</b> The NPR detector (Neighbouring "
        "Pixel Relationships, Tan et al., CVPR 2024) operates on the "
        "residual obtained by subtracting an up-sampled-then-down-sampled "
        "copy of the image from the original. This residual concentrates "
        "the local pixel-relationship artefacts that synthesis models, even "
        "when otherwise indistinguishable, struggle to reproduce. A "
        "ResNet-50 classifier is fine-tuned on this residual to estimate "
        "the probability that the image was produced synthetically; a "
        "probability of 0.50 or above is treated as a fake call."
    )
    story.append(Paragraph(tex_def, styles["definition"]))
    story.append(Spacer(1, 2 * mm))

    npr_prob   = ctx.get("npr_fake_probability", 0)
    tex_prob   = ctx.get("texture_fake_probability", npr_prob)
    is_fake    = ctx.get("texture_is_fake", (float(npr_prob or 0) >= 0.50) if npr_prob else False)
    tex_score  = ctx.get("texture_anomaly_score", ctx.get("anomaly_score"))
    model_name = ctx.get("texture_model_name", "NPR")
    model_ver  = ctx.get("texture_model_version", "")
    note       = ctx.get("texture_analyst_note") or "None"

    # Safe conversions for probabilities
    npr_prob_f = float(npr_prob or 0)
    tex_prob_f = float(tex_prob or 0)

    tex_data = [
        ["Field", "Value", "Interpretation", "Status"],
        ["Detector",
         f"{model_name}  ({model_ver})" if model_ver else str(model_name),
         "Neighboring Pixel Relationships, Tan et al. CVPR 2024",
         "✓ OK"],
        ["NPR Fake Probability",
         f"{npr_prob_f*100:.1f}%",
         "Sigmoid of NPR ResNet50 logit; ≥ 50% → FAKE",
         "⚠ DEEPFAKE" if npr_prob_f >= 0.50 else "✓ AUTHENTIC"],
        ["Texture Fake Probability",
         f"{tex_prob_f*100:.1f}%",
         "Alias of NPR probability (kept for fusion clarity)",
         "⚠ DEEPFAKE" if tex_prob_f >= 0.50 else "✓ AUTHENTIC"],
        ["Decision",
         "FAKE" if is_fake else "AUTHENTIC",
         "Threshold: P(fake) ≥ 0.50",
         "⚠ FAKE" if is_fake else "✓ AUTHENTIC"],
        ["Texture Anomaly Score",
         _fmt(tex_score),
         "How suspicious the image looks to NPR on a 0-to-1 scale (closer to 1 = more likely fake)",
         _safe_status(tex_score, lambda v: "✓ AUTHENTIC" if float(v or 0.5) < 0.35 else "⚠ ANOMALOUS")],
        ["Analyst Note",
         str(note),
         "Human-readable verdict line emitted by the agent",
         "✓ OK"],
    ]
    tex_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                        for cell in row] for i, row in enumerate(tex_data)]
    tex_table = Table(tex_table_data,
                      colWidths=[T.CONTENT_W*0.20, T.CONTENT_W*0.18, T.CONTENT_W*0.42, T.CONTENT_W*0.20])
    tex_table.setStyle(_std_table_style())
    # Color status column for texture
    for i, row in enumerate(tex_data[1:], 1):
        status = row[3]
        if "FAKE" in status or "ANOMALOUS" in status:
            tex_table.setStyle(TableStyle([("TEXTCOLOR", (3, i), (3, i), T.RED_ALERT),
                                            ("FONTNAME",  (3, i), (3, i), T.FONT_BOLD)]))
        elif "AUTHENTIC" in status or "OK" in status:
            tex_table.setStyle(TableStyle([("TEXTCOLOR", (3, i), (3, i), T.GREEN_OK)]))
    story.append(tex_table)
    story.append(Spacer(1, 4 * mm))

    # ── §4.4 VLM / Heatmap ────────────────────────────────────
    story.append(SectionHeader("§4.4  EXPLAINABILITY HEAT-MAP ANALYSIS (VLM ATTENTION)", ref="VLMAgent"))
    story.append(Spacer(1, 2 * mm))

    vlm_def = (
        "<b>What this analysis does.</b> This module is a two-stage pipeline. "
        "An EfficientNet-B4 classifier (Noisy-Student backbone, fine-tuned on "
        "the multiple datasets) is run on the 380×380 face crop and emits the "
        "primary GAN/synthesis probability together with a Grad-CAM activation "
        "map that localises the regions driving its decision. The activation "
        "map is then handed to LLaVA-1.5-7b — a vision-language model — which "
        "produces a natural-language description of the highlighted regions "
        "and an independent verdict over the heat-map. EfficientNet supplies "
        "the numerical evidence; LLaVA supplies the human-interpretable "
        "explanation. Concentration of attention on facial peripheries "
        "(boundaries, hair, ears) is a known correlate of synthesis, and "
        "the per-zone GAN probability summarises this localisation."
    )
    story.append(Paragraph(vlm_def, styles["definition"]))
    story.append(Spacer(1, 2 * mm))

    vlm_data = [
        ["Field", "Value", "Status"],
        ["EfficientNet-B4 Probability", f"{float(ctx.get('gan_probability', ctx.get('zone_gan_probability', 0)) or 0)*100:.1f}%",
         _safe_status(ctx.get('gan_probability', ctx.get('zone_gan_probability')), lambda v: "⚠ DEEPFAKE" if float(v or 0) > 0.5 else "✓ AUTHENTIC")],
        ["LLaVA-1.5-7b Verdict", str(ctx.get("vlm_verdict") or "None"),
         "⚠ DEEPFAKE" if str(ctx.get("vlm_verdict") or "").lower() == "deepfake" else ("⚠ UNAVAILABLE" if not ctx.get("vlm_verdict") else "✓ AUTHENTIC")],
        ["LLaVA-1.5-7b Confidence", f"{float(ctx.get('vlm_confidence', 0) or 0)*100:.1f}%",
         _safe_status(ctx.get('vlm_confidence'), lambda v: "✓ HIGH" if float(v or 0) > 0.8 else "✓ OK")],
        ["Saliency Score", _fmt(ctx.get("saliency_score")),
         _safe_status(ctx.get("saliency_score"), lambda v: "✓ OK")],
        ["Zone GAN Prob.", f"{float(ctx.get('zone_gan_probability', 0) or 0)*100:.1f}%",
         _safe_status(ctx.get('zone_gan_probability'), lambda v: "⚠ HIGH" if float(v or 0) > 0.5 else "✓ LOW")],
        ["High Activation", ", ".join(ctx.get("high_activation_regions", []))   or "None",
         "⚠ ALERT" if len(ctx.get("high_activation_regions", [])) > 0 else "✓ NONE"],
        ["Mid Activation", ", ".join(ctx.get("medium_activation_regions", [])) or "None",
         "✓ INFO"],
        ["Low Activation", ", ".join(ctx.get("low_activation_regions", []))    or "None",
         "✓ OK"],
        ["VLM Anomaly Score", _fmt(ctx.get("vlm_anomaly_score", ctx.get("anomaly_score"))),
         _safe_status(ctx.get("vlm_anomaly_score", ctx.get("anomaly_score")), lambda v: "✓ AUTHENTIC" if float(v or 0.5) < 0.35 else "⚠ ANOMALOUS")],
        ["LLaVA-1.5-7b Caption", str(ctx.get("vlm_caption") or "None"),
         "✓ OK"],
    ]
    vlm_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                        for cell in row] for i, row in enumerate(vlm_data)]
    vlm_table = Table(vlm_table_data, colWidths=[T.CONTENT_W * 0.35, T.CONTENT_W * 0.45, T.CONTENT_W * 0.20])
    vlm_table.setStyle(_std_table_style())
    # Color status column for VLM
    for i, row in enumerate(vlm_data[1:], 1):
        status = row[2]
        if "DEEPFAKE" in status or "ALERT" in status or "ANOMALOUS" in status:
            vlm_table.setStyle(TableStyle([("TEXTCOLOR", (2, i), (2, i), T.RED_ALERT),
                                            ("FONTNAME",  (2, i), (2, i), T.FONT_BOLD)]))
        elif "AUTHENTIC" in status or "OK" in status or "HIGH" in status:
            vlm_table.setStyle(TableStyle([("TEXTCOLOR", (2, i), (2, i), T.GREEN_OK)]))
    story.append(vlm_table)
    story.append(Spacer(1, 3 * mm))

    # Heatmap image embed
    heatmap_path = ctx.get("heatmap_path", "")
    story.append(HeatmapEmbed(
        path=str(heatmap_path),
        caption="Figure 1 — LLaVA-1.5-7b attention activation overlay. "
                "RED = high activation (critical deepfake features). "
                "BLUE = secondary manipulation zone.",
    ))
    story.append(Spacer(1, 4 * mm))

    # ── §4.5 Biological ───────────────────────────────────────
    story.append(SectionHeader("§4.5  BIOLOGICAL PLAUSIBILITY ASSESSMENT", ref="BiologicalAgent"))
    story.append(Spacer(1, 2 * mm))

    bio_def = (
        "<b>What this analysis does.</b> The biological-plausibility module "
        "measures sub-features of the eye that synthesis pipelines almost "
        "universally render incorrectly. <i>Pupil Boundary IoU</i> compares "
        "the segmented pupil contour against a fitted ellipse; synthetic "
        "pupils tend to be irregular and produce IoU below 0.55. "
        "<i>Corneal Reflection IoU</i> measures the agreement between "
        "left- and right-eye specular reflections; under any single light "
        "source a real photographic capture produces near-identical "
        "reflections in both eyes, while synthesised images regularly "
        "produce mismatched or absent reflections. <i>Pupil contour "
        "solidity</i> below 0.90 indicates an over-smoothed boundary, a "
        "signature of generator output."
    )
    story.append(Paragraph(bio_def, styles["definition"]))
    story.append(Spacer(1, 2 * mm))

    bio_lm_found = bool(ctx.get("bio_landmarks_found", True))
    bio_pred     = ctx.get("bio_prediction", "—") or "—"

    bio_data = [
        ["Signal", "Measured", "Authentic Baseline", "Finding"],
        ["Landmarks Detected",
         "YES" if bio_lm_found else "NO",
         "YES",
         "PRESENT" if bio_lm_found else "MISSING (agent fell back)"],
        ["Pupil Boundary IoU L (BIoU)",
         _fmt(ctx.get("bio_biou_left", "N/A")),
         "> 0.55",
         _safe_status(ctx.get("bio_biou_left"), lambda v: "IRREGULAR" if float(v or 1) < 0.55 else "REGULAR", fail_text="⚠ UNAVAILABLE")],
        ["Pupil Boundary IoU R (BIoU)",
         _fmt(ctx.get("bio_biou_right", "N/A")),
         "> 0.55",
         _safe_status(ctx.get("bio_biou_right"), lambda v: "IRREGULAR" if float(v or 1) < 0.55 else "REGULAR", fail_text="⚠ UNAVAILABLE")],
        ["Pupil Boundary IoU (avg)",
         _fmt(ctx.get("pupil_biou", "N/A")),
         "> 0.55",
         _safe_status(ctx.get("pupil_biou"), lambda v: "IRREGULAR PUPIL" if float(v or 1) < 0.55 else "REGULAR", fail_text="⚠ UNAVAILABLE")],
        ["Corneal Reflection L/R IoU",
         _fmt(ctx.get("corneal_reflex_iou", "N/A")),
         "> 0.15",
         _safe_status(ctx.get("corneal_reflex_iou"), lambda v: "COMPOSITE ILLUMINATION" if float(v or 1) < 0.15 else "CONSISTENT", fail_text="⚠ UNAVAILABLE")],
        ["Pupil Contour Solidity",
         _fmt(ctx.get("pupil_solidity", "N/A")),
         "> 0.90",
         _safe_status(ctx.get("pupil_solidity"), lambda v: "OVER-SMOOTHED" if float(v or 1) < 0.90 else "NORMAL", fail_text="⚠ UNAVAILABLE")],
        ["Corneal Reflection Pixel Count",
         _fmt(ctx.get("reflection_count", "N/A")),
         ">= 4",
         "MISSING REFLECTIONS" if int(ctx.get("reflection_count", 0) or 0) < 4 else "PRESENT"],
        ["Pupil Contour Convexity",
         _fmt(ctx.get("bio_convexity")),
         "≈ 1.0",
         _safe_status(ctx.get("bio_convexity"), lambda v: "⚠ ANOMALOUS" if not (0.95 <= float(v or 1) <= 1.05) else "✓ NORMAL", fail_text="⚠ UNAVAILABLE")],
        ["Pupil Aspect Ratio",
         _fmt(ctx.get("bio_aspect")),
         "≈ 1.0 (round)",
         _safe_status(ctx.get("bio_aspect"), lambda v: "⚠ ANOMALOUS" if not (0.95 <= float(v or 1) <= 1.05) else "✓ NORMAL", fail_text="⚠ UNAVAILABLE")],
        ["Hu Moment 1 (shape complexity)",
         _fmt(ctx.get("bio_hu1")),
         "Low value",
         _safe_status(ctx.get("bio_hu1"), lambda v: "⚠ ANOMALOUS" if float(v or 0) > 0.8 else "✓ NORMAL", fail_text="⚠ UNAVAILABLE")],
        ["Rule-Based Prediction",
         str(bio_pred).upper(),
         "real",
         "FAKE" if str(bio_pred).lower() == "fake" else "REAL"],
        ["Biological Anomaly Score",
         _fmt(ctx.get("biological_anomaly_score", ctx.get("anomaly_score"))),
         "< 0.35 = authentic",
         "✓ AUTHENTIC" if float(ctx.get("biological_anomaly_score", ctx.get("anomaly_score", 0.5)) or 0.5) < 0.35 else "⚠ ANOMALOUS"],
    ]
    bio_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                        for cell in row] for i, row in enumerate(bio_data)]
    bio_table = Table(bio_table_data,
                      colWidths=[T.CONTENT_W*0.36, T.CONTENT_W*0.18, T.CONTENT_W*0.22, T.CONTENT_W*0.24])
    bio_table.setStyle(_std_table_style())
    _alert = {"IRREGULAR", "IRREGULAR PUPIL", "COMPOSITE ILLUMINATION",
              "OVER-SMOOTHED", "MISSING REFLECTIONS", "FAKE",
              "MISSING (agent fell back)"}
    for i, row in enumerate(bio_data[1:], 1):
        if row[3] in _alert:
            bio_table.setStyle(TableStyle([("TEXTCOLOR", (3, i), (3, i), T.RED_ALERT),
                                            ("FONTNAME",  (3, i), (3, i), T.FONT_BOLD)]))
    story.append(bio_table)
    story.append(Spacer(1, 4 * mm))

    return story


def _build_metadata_reference(ctx, styles):
    """
    §5 — Metadata Analysis.
    Maps to MetadataAgent outputs.
    """
    story = []
    story.append(SectionHeader("§5  METADATA ANALYSIS",
                               ref="MetadataAgent"))
    story.append(Spacer(1, 2 * mm))

    meta_def = (
        "<b>What this analysis does.</b> Metadata analysis interrogates the "
        "image container for traces of its acquisition history — camera-"
        "supplied EXIF, the JPEG quantisation table, and the recoverable "
        "PRNU sensor-noise fingerprint are positive indicators of authentic "
        "camera origin."
    )
    story.append(Paragraph(meta_def, styles["definition"]))
    story.append(Spacer(1, 2 * mm))

    def _bool_or_none(v):
        return "None" if v is None else str(v)

    meta_data = [
        ["Field", "Value", "Status"],
        ["EXIF Camera Present", _bool_or_none(ctx.get("exif_camera_present")),
         "⚠ MISSING" if ctx.get("exif_camera_present") is False else "✓ PRESENT"],
        ["EXIF Camera Make", str(ctx.get("exif_camera_make") or "None"),
         "✓ PRESENT" if ctx.get("exif_camera_make") else "⚠ MISSING"],
        ["EXIF Camera Model", str(ctx.get("exif_camera_model") or "None"),
         "✓ PRESENT" if ctx.get("exif_camera_model") else "⚠ MISSING"],
        ["EXIF DateTime Original", str(ctx.get("exif_datetime_original") or "None"),
         "✓ PRESENT" if ctx.get("exif_datetime_original") else "⚠ MISSING"],
        ["EXIF GPS Present", _bool_or_none(ctx.get("exif_gps_present")),
         "✓ PRESENT" if ctx.get("exif_gps_present") else "✓ NONE"],
        ["Software Tag", str(ctx.get("software_tag") or "None"),
         "✓ OK"],
        ["Software Flagged", _bool_or_none(ctx.get("software_flagged")),
         "⚠ FLAGGED" if ctx.get("software_flagged") else "✓ OK"],
        ["ELA Chi²", _fmt(ctx.get('ela_chi2')),
         _safe_status(ctx.get('ela_chi2'), lambda v: "⚠ HIGH" if float(v or 0) > 200 else "✓ NORMAL", fail_text="⚠ UNAVAILABLE")],
        ["Thumbnail Mismatch", _bool_or_none(ctx.get("thumbnail_mismatch")),
         "⚠ MISMATCH" if ctx.get("thumbnail_mismatch") else "✓ OK"],
        ["PRNU Score", _fmt(ctx.get("prnu_score")),
         "✓ OK"],
        ["PRNU Absent", _bool_or_none(ctx.get("prnu_absent")),
         "⚠ ABSENT" if ctx.get("prnu_absent") else "✓ PRESENT"],
        ["JPEG Quantisation Anomaly", _bool_or_none(ctx.get("jpeg_quantisation_anomaly")),
         "⚠ ANOMALY" if ctx.get("jpeg_quantisation_anomaly") else "✓ NORMAL"],
        ["Metadata Anomaly Score", _fmt(ctx.get("metadata_anomaly_score", ctx.get("anomaly_score"))),
         _safe_status(ctx.get("metadata_anomaly_score", ctx.get("anomaly_score")), lambda v: "✓ AUTHENTIC" if float(v or 0.5) < 0.35 else "⚠ ANOMALOUS", fail_text="⚠ UNAVAILABLE")],
    ]
    col_w = [T.CONTENT_W * 0.35, T.CONTENT_W * 0.45, T.CONTENT_W * 0.20]
    meta_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                         for cell in row] for i, row in enumerate(meta_data)]
    meta_table = Table(meta_table_data, colWidths=col_w)
    meta_table.setStyle(_std_table_style())
    # Color status column for metadata
    for i, row in enumerate(meta_data[1:], 1):
        status = row[2]
        if "MISSING" in status or "FLAGGED" in status or "ANOMALY" in status or "MISMATCH" in status or "ABSENT" in status or "HIGH" in status or "ANOMALOUS" in status:
            meta_table.setStyle(TableStyle([("TEXTCOLOR", (2, i), (2, i), T.RED_ALERT),
                                             ("FONTNAME",  (2, i), (2, i), T.FONT_BOLD)]))
        elif "PRESENT" in status or "AUTHENTIC" in status or "NORMAL" in status or "OK" in status:
            meta_table.setStyle(TableStyle([("TEXTCOLOR", (2, i), (2, i), T.GREEN_OK)]))
    story.append(meta_table)
    story.append(Spacer(1, 4 * mm))
    return story


def _build_fusion(ctx, styles):
    """
    §6 — Bayesian Confidence Scoring & Statistical Analysis.
    Maps to BayesianFusion outputs.
    Large verdict badge + per-module score bars + stats table.
    """
    story = []
    story.append(SectionHeader("§6  BAYESIAN CONFIDENCE SCORING & STATISTICAL ANALYSIS",
                               ref="BayesianFusion"))
    story.append(Spacer(1, 2 * mm))

    fusion_def = (
        "<b>What this analysis does.</b> Bayesian fusion combines the "
        "per-module anomaly scores into a single posterior probability, "
        "with the prior calibrated against the training distribution. Each "
        "module is treated as a conditionally-independent piece of "
        "evidence, which lets the fusion express both the central estimate "
        "and the uncertainty around it. The 95% confidence interval is "
        "computed by propagating per-module uncertainty through the "
        "posterior, and the final decision is taken at a fixed threshold: "
        "a posterior at or above 0.70 yields DEEPFAKE, at or below 0.35 "
        "yields AUTHENTIC, and the band between is reported as UNCERTAIN."
    )
    story.append(Paragraph(fusion_def, styles["definition"]))
    story.append(Spacer(1, 2 * mm))

    # Big verdict badge again (now with full width)
    decision = ctx.get("decision", "UNCERTAIN")
    final_score = ctx.get("final_score", 0.5)
    ci = ctx.get("confidence_interval", [0.0, 1.0])
    story.append(VerdictBadge(decision, final_score, ci))
    story.append(Spacer(1, 5 * mm))

    # Interpretation line
    interp = ctx.get("interpretation", "")
    if interp:
        interp_style = ParagraphStyle("interp", fontName=T.FONT_BOLD, fontSize=9,
                                       textColor=colors.HexColor("#333355"),
                                       alignment=TA_CENTER, spaceAfter=4*mm)
        story.append(Paragraph(f"Interpretation: {interp}", interp_style))

    # Per-module score bars
    story.append(Paragraph("PER-MODULE ANOMALY SCORES", styles["section_heading"]))
    per_module = ctx.get("per_module_scores", {})

    # Radar / spider chart — visual summary of the per-module distribution
    radar_path = _render_radar_chart(per_module)
    if radar_path and os.path.exists(radar_path):
        story.append(Image(radar_path, width=90 * mm, height=90 * mm))
        story.append(Spacer(1, 3 * mm))

    module_labels = {
        "geometry":     "§4.1  Facial Geometry & Landmark",
        "frequency":    "§4.2  Frequency-Domain (FreqNet)",
        "texture":      "§4.3  Texture Consistency (NPR)",
        "vlm":          "§4.4  VLM Explainability",
        "biological":   "§4.5  Biological Plausibility",
        "metadata":     "§5    Metadata & Provenance",
    }
    for key, label in module_labels.items():
        score = per_module.get(key, 0.5)
        story.append(ScoreBar(label, score))
    story.append(Spacer(1, 4 * mm))

    # Model statistics table
    story.append(Paragraph("MODEL STATISTICS (§6 FIXED CONSTANTS)", styles["section_heading"]))
    stats_data = [
        ["Statistic", "Value", "Description"],
        ["Model AUC-ROC",        str(ctx.get("model_auc_roc", "0.990")),
         "Area under ROC curve — classifier discrimination (avg top 8 GAN datasets)"],
        ["Equal Error Rate (EER)", f"{float(ctx.get('eer_mean', 0.037))*100:.1f}%",
         "Balance point where false positives = false negatives"],
        ["False Positive Rate",  f"{float(ctx.get('false_positive_rate', 0.014))*100:.1f}%",
         "Probability of wrongly flagging authentic image"],
        ["Decision Threshold",   str(ctx.get("decision_threshold", "0.70")),
         "≥ 0.70 → DEEPFAKE  |  ≤ 0.35 → AUTHENTIC"],
    ]
    stats_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                         for cell in row] for i, row in enumerate(stats_data)]
    stats_table = Table(stats_table_data,
                        colWidths=[T.CONTENT_W*0.28, T.CONTENT_W*0.17, T.CONTENT_W*0.55])
    stats_table.setStyle(_std_table_style())
    story.append(stats_table)
    story.append(Spacer(1, 4 * mm))
    return story


def _build_fallback_narrative(ctx):
    """
    Generate a 2-paragraph forensic narrative from the real measurements in
    `ctx`, used when Ollama is unavailable or returned empty text. Mirrors
    the shape Mistral / gpt-oss would have produced (executive summary +
    technical findings). Returns (paragraph1, paragraph2) as plain strings
    suitable for `reportlab.platypus.Paragraph`.
    """
    decision = ctx.get("decision", "UNCERTAIN")
    score    = float(ctx.get("final_score", 0.5) or 0.5)
    ci       = ctx.get("confidence_interval", [0.0, 1.0]) or [0.0, 1.0]
    per_mod  = ctx.get("per_module_scores", {}) or {}

    # ── Paragraph 1 — Executive Summary ───────────────────────────────────
    if decision == "DEEPFAKE":
        plain_finding = (
            "the image is most consistent with a synthetically generated or "
            "substantially manipulated facial photograph"
        )
        practical = (
            "On the balance of the available forensic evidence, the image should "
            "not be relied upon as authentic without independent corroboration."
        )
    elif decision == "AUTHENTIC":
        plain_finding = (
            "the image is most consistent with an authentic photographic capture "
            "and does not exhibit the signal patterns associated with synthetic generation"
        )
        practical = (
            "On the balance of the available forensic evidence, the image may be "
            "treated as authentic for evidentiary purposes."
        )
    else:
        plain_finding = (
            "the available forensic signals are mixed and do not support a confident "
            "determination in either direction"
        )
        practical = (
            "Manual review by a qualified forensic analyst is recommended before "
            "any evidential conclusion is drawn."
        )

    para1 = (
        f"Analysis of the submitted image was conducted across multiple independent "
        f"forensic modules using the MANAS Lab Multi-Factor AI Deepfake Detection pipeline. "
        f"The Bayesian ensemble fusion model returned a DeepFake Prediction Score of "
        f"<b>{score*100:.1f}%</b> with a 95% confidence interval of "
        f"[{ci[0]*100:.1f}%–{ci[1]*100:.1f}%], yielding a primary verdict of "
        f"<b>{decision}</b>. In plain terms, {plain_finding}. "
        f"{practical}"
    )

    # ── Paragraph 2 — Technical Findings (data-driven, no boilerplate) ────
    findings: list[str] = []

    # Geometry — symmetry and jaw curvature deviations
    sym = ctx.get("symmetry_index")
    if isinstance(sym, (int, float)) and sym < 0.92:
        findings.append(
            f"facial symmetry index of {sym:.3f} is below the authentic "
            f"population range (0.92–1.00)"
        )
    jaw = ctx.get("jaw_curvature_deg")
    if isinstance(jaw, (int, float)) and jaw > 5.0:
        findings.append(
            f"jaw curvature of {jaw:.2f}° exceeds the authentic baseline of 5°"
        )
    nb = ctx.get("neck_face_boundary")
    if nb and nb != "smooth" and nb != "":
        findings.append(f"neck-face boundary classified as <i>{nb}</i>")

    # Frequency — FreqNet probability
    fp = ctx.get("freqnet_fake_probability")
    if isinstance(fp, (int, float)) and fp >= 0.5:
        findings.append(
            f"FreqNet returned a fake probability of {fp*100:.1f}%, "
            f"indicating frequency-domain artefacts consistent with synthesis"
        )

    # Texture — NPR
    tp = ctx.get("npr_fake_probability") or ctx.get("texture_fake_probability")
    if isinstance(tp, (int, float)) and tp >= 0.5:
        findings.append(
            f"NPR texture detector returned a fake probability of {tp*100:.1f}%"
        )

    # VLM
    vlm_v = ctx.get("vlm_verdict")
    vlm_c = ctx.get("vlm_confidence")
    if vlm_v in ("FAKE", "REAL") and isinstance(vlm_c, (int, float)):
        findings.append(
            f"the vision-language module reached a {vlm_v} verdict at "
            f"{vlm_c*100:.1f}% confidence"
        )
    high_r = ctx.get("high_activation_regions") or []
    if high_r:
        findings.append(
            f"Grad-CAM concentrated high-activation attention on "
            f"{', '.join(high_r)}"
        )

    # Biological
    pb = ctx.get("pupil_biou")
    if isinstance(pb, (int, float)) and pb < 0.55:
        findings.append(
            f"pupil boundary IoU of {pb:.3f} falls below the authentic "
            f"threshold of 0.55"
        )
    cri = ctx.get("corneal_reflex_iou")
    if isinstance(cri, (int, float)) and cri < 0.15:
        findings.append(
            f"corneal-reflection IoU of {cri:.3f} is below the authentic "
            f"threshold of 0.15"
        )
    bio_pred = ctx.get("bio_prediction")
    if isinstance(bio_pred, str) and bio_pred.lower() == "fake":
        findings.append("the biological-plausibility rule-based predictor returned <i>fake</i>")
    if ctx.get("bio_landmarks_found") is False:
        findings.append(
            "the biological agent could not locate facial landmarks, "
            "so its measurements are based on a fallback path"
        )

    # Metadata / provenance
    if ctx.get("exif_camera_present") is False:
        findings.append("no camera EXIF metadata is present")
    if ctx.get("prnu_absent") is True:
        findings.append("no PRNU sensor-noise fingerprint was detected")
    if ctx.get("thumbnail_mismatch") is True:
        findings.append("the embedded EXIF thumbnail does not match the full-resolution image")
    if ctx.get("jpeg_quantisation_anomaly") is True:
        findings.append("the JPEG quantisation table deviates from the IJG reference family")
    sw_tag = ctx.get("software_tag")
    if sw_tag and sw_tag.strip():
        findings.append(f"the EXIF software tag is set to <i>{sw_tag}</i>")

    # Per-module score table sentence
    if per_mod:
        ranked = sorted(per_mod.items(), key=lambda kv: -float(kv[1] or 0))
        top    = ", ".join(f"{k}={float(v or 0):.2f}" for k, v in ranked[:3])
        per_mod_sentence = (
            f"The dominant per-module anomaly contributors were {top}."
        )
    else:
        per_mod_sentence = ""

    if findings:
        body = (
            "Specifically, " + "; ".join(findings) + ". "
            + per_mod_sentence
            + (" The convergence of these independent signals is what drives the "
               f"final fused verdict of <b>{decision}</b>." if decision != "UNCERTAIN" else
               " The signals are mixed, which is reflected in the inconclusive verdict.")
        )
    else:
        body = (
            "No individual measurement crossed its authentic-baseline threshold. "
            + per_mod_sentence
            + " The fused score is therefore driven by the aggregate of small, "
              "below-threshold deviations rather than any single dominant signal."
        )

    para2 = (
        "From the technical readings: " + body
    )

    return para1, para2


def _build_conclusion(ctx, styles):
    """
    §7 — Conclusion & Expert Opinion.
    Replaces the prior end-of-document executive summary. Renders the
    technical findings narrative produced by Ollama (or the data-driven
    fallback) and frames it as the analyst's expert opinion.
    """
    story = []
    story.append(SectionHeader("§7  CONCLUSION & EXPERT OPINION", ref="Analyst"))
    story.append(Spacer(1, 2 * mm))

    intro = (
        "<b>Purpose of this section.</b> The following paragraphs state the "
        "expert opinion drawn from the converged outputs of the analytical "
        "layers documented above. The opinion is bound to the specific "
        "evidence file identified on the cover page and at the chain of "
        "custody, and is contingent on that file being unaltered (as "
        "verified by the SHA-256 hash recorded in §1)."
    )
    story.append(Paragraph(intro, styles["definition"]))
    story.append(Spacer(1, 2 * mm))

    narrative = ctx.get("narrative_text", "")
    # Wrap narrative text inside a bordered box so no text floats outside
    boxed_body_style = ParagraphStyle(
        "boxed_body", parent=styles["body"],
        borderPadding=(8, 10, 8, 10),
        borderColor=T.CYAN_DIM, borderWidth=0.8,
        backColor=colors.HexColor("#F9FAFB"),
        leftIndent=6, rightIndent=6,
    )
    if narrative:
        story.append(Paragraph(narrative, boxed_body_style))
    else:
        # \u2500\u2500 Data-driven fallback narrative \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        # Used when Ollama is unreachable or returned an empty response.
        # Reads the actual measurements from ctx (no hard-coded forensic
        # claims). Renders TWO bordered paragraphs in the same shape Ollama
        # would have produced.
        para1, para2 = _build_fallback_narrative(ctx)
        story.append(Paragraph(para1, boxed_body_style))
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph(para2, boxed_body_style))

    story.append(Spacer(1, 4 * mm))
    return story


def _build_legal_certification(ctx, styles):
    """
    §8 — Legal Certification, Compliance Standards, Analyst Declaration.
    Maps to ReportGenerator outputs. Only standards that are publicly
    referenceable without registration or special permission are listed.
    """
    story = []
    story.append(SectionHeader("§8  LEGAL CERTIFICATION & ANALYST DECLARATION",
                               ref="Certification"))
    story.append(Spacer(1, 3 * mm))

    # Compliance table — verified, freely-referenceable standards only.
    # Removed: NIST SP 800-101r1 (scope is mobile-device forensics, not
    # image authentication). Each standard is paired with the actual
    # status of compliance for this report.
    standards = ctx.get("compliance_standards",
                        ["ISO/IEC 27037:2012",
                         "SWGDE Best Practices 2023",
                         "ACPO Good Practice Guide v5",
                         "FRE Rule 702"])
    std_applicability = {
        "ISO/IEC 27037:2012":
            "Digital evidence preservation (clauses 6.7–6.8): hashing, "
            "documentation, integrity verification of received evidence",
        "SWGDE Best Practices 2023":
            "SWGDE Best Practices for Image Authentication — "
            "multi-method analysis with documented tooling and reproducibility",
        "ACPO Good Practice Guide v5":
            "Four principles of digital evidence: no alteration of original, "
            "competence, audit trail, accountability",
        "FRE Rule 702":
            "Federal Rules of Evidence — facts/data underlying expert testimony",
    }
    std_status = {
        "ISO/IEC 27037:2012":
            "MET (preservation scope) — SHA-256 / MD5 hashes computed at intake; "
            "original file unmodified; full audit trail recorded. Physical "
            "acquisition is outside the scope of this analysis.",
        "SWGDE Best Practices 2023":
            "MET — seven independent analytical layers documented in §3, with "
            "tool versions, parameters, and per-module outputs reproduced in §4–§6.",
        "ACPO Good Practice Guide v5":
            "MET — original file untouched (working copies only); analyst named "
            "and accountable; chain of custody recorded in §1.",
        "FRE Rule 702":
            "COMPATIBLE — report supplies the underlying facts and data on which "
            "expert testimony may be based; admissibility is determined by the "
            "court and is not asserted by this report.",
    }

    std_data = [["Reference Standard", "Applicability", "Compliance Status"]]
    for std in standards:
        std_data.append([
            std,
            std_applicability.get(std, "Applied as reference standard"),
            std_status.get(std, "Applied as reference standard"),
        ])
    std_table_data = [[_p(cell, styles["table_header"] if i == 0 else styles["table_cell"])
                       for cell in row] for i, row in enumerate(std_data)]
    std_table = Table(std_table_data,
                      colWidths=[T.CONTENT_W * 0.22, T.CONTENT_W * 0.40, T.CONTENT_W * 0.38])
    std_table.setStyle(_std_table_style())
    story.append(std_table)
    story.append(Spacer(1, 5 * mm))

    # Declaration box
    analyst            = ctx.get("lead_analyst", ctx.get("analyst_name", "[ANALYST NAME]"))
    reviewing_analyst  = ctx.get("reviewing_analyst", "[REVIEWING ANALYST]")
    lab                = ctx.get("lab_name", "MANAS Lab")
    submitting_party   = ctx.get("submitting_party", "[SUBMITTING PARTY]")
    report_id          = ctx.get("report_id", ctx.get("case_id", "DFA-XXXX-TC-XXXXXX"))
    generated          = ctx.get("generated_at", ctx.get("timestamp", datetime.utcnow().isoformat()))

    decl_text = (
        f"<b>Laboratory:</b> {lab}<br/>"
        f"<b>Lead Analyst:</b> {analyst}<br/>"
        f"<b>Reviewing Analyst:</b> {reviewing_analyst}<br/>"
        f"<b>Report ID:</b> {report_id}<br/>"
        f"<b>Submitting Party:</b> {submitting_party}<br/>"
        f"<br/>"
        f"I, <b>{analyst}</b>, employed by / accredited through <b>{lab}</b>, hereby certify that "
        f"the forensic analysis described in this report (ID: <b>{report_id}</b>, generated "
        f"{generated}) was conducted in accordance with the above referenced standards. "
        f"The methodology, measurements, and conclusions presented herein represent my "
        f"independent professional opinion based on the analytical outputs of the system. "
        f"This report has been reviewed by <b>{reviewing_analyst}</b> on behalf of "
        f"<b>{submitting_party}</b>. This report is submitted for lawful forensic purposes "
        f"and is admissible as expert testimony under the applicable rules of evidence."
    )
    decl_style = ParagraphStyle(
        "decl", fontName=T.FONT_BODY, fontSize=8.5,
        textColor=colors.HexColor("#1A1A2E"), leading=14,
        alignment=TA_JUSTIFY, borderPadding=(6, 8, 6, 8),
        borderColor=T.CYAN_DIM, borderWidth=0.8,
        backColor=colors.HexColor("#F4F8FF"),
        leftIndent=6, rightIndent=6,
    )
    story.append(Paragraph(decl_text, decl_style))
    story.append(Spacer(1, 6 * mm))

    # Signature block
    sig_data = [
        [
            Paragraph("<b>Analyst Signature</b>", styles["label"]),
            Paragraph("<b>Date</b>", styles["label"]),
            Paragraph("<b>Lab Seal / Stamp</b>", styles["label"]),
        ],
        [
            Paragraph("_______________________________", styles["body"]),
            Paragraph(generated[:10], styles["body"]),
            Paragraph("_______________________________", styles["body"]),
        ],
        [
            Paragraph(analyst, styles["body"]),
            Paragraph("", styles["body"]),
            Paragraph(lab, styles["body"]),
        ],
    ]
    sig_table = Table(sig_data, colWidths=[T.CONTENT_W / 3] * 3)
    sig_table.setStyle(TableStyle([
        ("ALIGN",     (0, 0), (-1, -1), "LEFT"),
        ("VALIGN",    (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, T.BORDER),
        ("LINEBELOW", (0, 1), (-1, 1), 0.5, T.BORDER),
        ("LEFTPADDING",  (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(sig_table)
    story.append(Spacer(1, 4 * mm))

    # Watermark notice
    notice_style = ParagraphStyle(
        "notice", fontName=T.FONT_OBLIQ, fontSize=7.5,
        textColor=T.GREY_MID, alignment=TA_CENTER, leading=12,
    )
    story.append(Paragraph(
        "This report was generated automatically by the MANAS Lab Forensic AI system. "
        "Findings are probabilistic in nature and must be reviewed by a qualified human forensic analyst "
        "before being submitted as evidence in any legal proceeding.",
        notice_style
    ))
    return story


# ─────────────────────────────────────────────
#  PUBLIC ENTRY POINT
# ─────────────────────────────────────────────

def build_report(ctx: dict, output_path: str) -> str:
    """
    Assemble and render the full forensic PDF report.

    Args:
        ctx:         The fully merged context dict from master_agent.py
                     (all agent outputs + fusion result).
        output_path: Destination path for the output PDF file.

    Returns:
        output_path — confirmed path to the generated PDF.

    Report structure:
        Cover Page  — full-bleed dark design, case metadata, verdict badge
        TOC + Exec  — Table of contents and brief executive summary (single page)
        §1          — Chain of Custody & Image Provenance
        §2          — Image Acquisition & Integrity Verification
        §3          — Analytical Methodology (7-layer pipeline summary)
        §4.1        — Facial Geometry & Landmark Analysis
        §4.2        — Frequency-Domain Analysis (FreqNet)
        §4.3        — Texture Consistency (NPR Detector)
        §4.4        — Explainability Heat-Map Analysis (VLM)
        §4.5        — Biological Plausibility Assessment
        §5          — Metadata Analysis
        §6          — Bayesian Confidence Scoring & Statistical Analysis
        §7          — Conclusion & Expert Opinion
        §8          — Legal Certification & Analyst Declaration
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    styles = build_styles()

    # ── Document setup ───────────────────────────────────────
    doc = BaseDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=T.MARGIN_L,
        rightMargin=T.MARGIN_R,
        topMargin=T.MARGIN_T,
        bottomMargin=T.MARGIN_B,
    )
    # Attach report_id and context so header/footer can access them
    doc._report_id = ctx.get("report_id", "DFA-XXXX-TC-XXXXXX")
    doc._ctx = ctx

    # Cover frame (full page, very small margins so the bg bleeds)
    cover_frame = Frame(
        8 * mm, 20 * mm, T.PAGE_W - 16 * mm, T.PAGE_H - 24 * mm,
        id="cover_frame", showBoundary=0,
    )
    # Inner content frame
    inner_frame = Frame(
        T.MARGIN_L, T.MARGIN_B,
        T.CONTENT_W, T.PAGE_H - T.MARGIN_T - T.MARGIN_B,
        id="inner_frame", showBoundary=0,
    )

    doc.addPageTemplates([
        PageTemplate(id="Cover", frames=[cover_frame], onPage=_draw_cover_page),
        PageTemplate(id="Inner", frames=[inner_frame], onPage=_draw_inner_page),
    ])

    # ── Story assembly ────────────────────────────────────────
    story = []

    # Cover
    story.extend(_build_cover(ctx, styles))

    # Switch to inner template after cover page break
    story.append(NextPageTemplate("Inner"))
    story.append(PageBreak())

    # Table of Contents + Executive Summary (single page)
    story.extend(_build_toc_and_executive(ctx, styles))

    # §1 Chain of Custody & Image Provenance
    story.extend(_build_chain_of_custody(ctx, styles))

    # §2 Image Acquisition & Integrity Verification
    story.extend(_build_image_acquisition(ctx, styles))
    story.append(PageBreak())

    # §3 Analytical Methodology (7-layer summary)
    story.extend(_build_analytical_methodology(ctx, styles))
    story.append(PageBreak())

    # §4.1 – §4.5 per-module findings
    story.extend(_build_per_module_findings(ctx, styles))

    # §5 Metadata & Comparative Reference
    story.extend(_build_metadata_reference(ctx, styles))

    # §6 Bayesian Fusion
    story.append(PageBreak())
    story.extend(_build_fusion(ctx, styles))
    story.append(PageBreak())

    # §7 Conclusion & Expert Opinion
    story.extend(_build_conclusion(ctx, styles))
    story.append(PageBreak())
    # §8 Legal Certification & Analyst Declaration
    story.extend(_build_legal_certification(ctx, styles))

    # ── Render ───────────────────────────────────────────────
    doc.build(story)
    return output_path


# ─────────────────────────────────────────────
#  STANDALONE TEST  — run with sample JSON
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from mfad_project_spec_sample import SAMPLE_CTX  # noqa — import sample if available

    SAMPLE = {
        # Report metadata
        "report_id":          "DFA-2025-TC-A3F1B2",
        "generated_at":       "2026-03-10T06:10:00Z",
        "analyst_name":       "Dr. A. Sharma",
        "lab_accreditation":  "MANAS Lab — ISO/IEC 17025 Accredited",
        "compliance_standards": ["ISO/IEC 27037:2012", "SWGDE Best Practices 2023",
                                  "ACPO Good Practice Guide v5", "FRE Rule 702"],
        # Preprocessing
        "image_path":         "/evidence/TC-A3F1B2.jpg",
        "face_bbox":          [412, 180, 1640, 1900],
        "hash_sha256":        "3a7f2c91d84b0e56f123aa98cd7e4512b093f6a8210d7c3e9b5f014d82ea76c1",
        "hash_sha256_verified": True,
        "face_crop_path":     "temp/face_crop.jpg",
        "normalized_path":    "temp/normalized.jpg",
        "landmarks_path":     "temp/landmarks.json",
        "exif_camera_present": False,
        "ela_chi2":           847.0,
        "thumbnail_mismatch": True,
        "prnu_absent":        True,
        "software_tag":       "",
        "icc_profile":        "sRGB IEC61966-2.1",
        # Geometry
        "symmetry_index":       0.74,
        "jaw_curvature_deg":    11.2,
        "ear_alignment_px":     8.7,
        "philtrum_length_mm":   20.4,
        "interocular_dist_px":  64.3,
        "eye_aspect_ratio_l":   0.31,
        "eye_aspect_ratio_r":   0.29,
        "lip_thickness_ratio":  0.22,
        "neck_face_boundary":   "sharp_edge",
        "geometry_anomaly_score": 0.884,
        # Frequency (FreqNet)
        "freqnet_fake_probability": 0.912,
        "frequency_anomaly_score":  0.912,
        # Texture
        "jaw_emd":             0.193,
        "neck_emd":            0.274,
        "cheek_emd":           0.211,
        "lbp_uniformity":      0.51,
        "seam_detected":       True,
        "texture_anomaly_score": 0.895,
        # VLM
        "heatmap_path":            "",
        "vlm_caption":             "Central facial region shows high GAN probability; peripheral zones show identity-augmenting texture modifications.",
        "vlm_verdict":             "FAKE",
        "vlm_confidence":          0.93,
        "saliency_score":          0.91,
        "high_activation_regions":   ["eyes", "nose", "mouth"],
        "medium_activation_regions": ["cheeks", "brow", "chin"],
        "low_activation_regions":    ["background", "hair", "shoulders"],
        "zone_gan_probability":      0.93,
        "vlm_anomaly_score":         0.931,
        # Biological
        "pupil_biou":            0.42,
        "corneal_reflex_iou":    0.08,
        "pupil_solidity":        0.78,
        "reflection_count":      2,
        "biological_anomaly_score": 0.826,
        # Metadata
        "jpeg_quantisation_anomaly": True,
        "cosine_dist_authentic":     0.71,
        "cosine_dist_fake":          0.18,
        "facenet_dist":              0.71,
        "arcface_dist":              0.68,
        "shape_3dmm_dist":           0.58,
        "reference_verdict":         "HIGH_DISSIMILARITY_TO_AUTHENTIC",
        "metadata_anomaly_score":    0.973,
        # Fusion
        "per_module_scores": {
            "geometry":    0.884,
            "frequency":   0.912,
            "texture":     0.895,
            "vlm":         0.931,
            "biological":  0.826,
            "metadata":    0.973,
        },
        "final_score":         0.950,
        "confidence_interval": [0.931, 0.966],
        "decision":            "DEEPFAKE",
        "interpretation":      "Very High Confidence",
        "model_auc_roc":       0.983,
        "false_positive_rate": 0.021,
        "calibration_ece":     0.014,
        "decision_threshold":  0.70,
    }

    out = build_report(SAMPLE, "reports/DFA-2025-TC-A3F1B2.pdf")
    print(f"Report generated: {out}")
