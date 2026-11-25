"""Template `iso_a3_s1` (selection): a layout used only to choose between runs.

Monospaced Liberation Mono lettering (CAD-plotter look), line group 0.35, a
plain frame without centring marks, a narrow two-column title block with
lower-case labels, a parts list with its header on top, and the multiplication
sign U+00D7 in counts (no space after it) and chamfers (spec P1.2a). Content comes from the ISO
vocabulary; first-angle projection. It produces `dev` sheets only, never `train` or `test`.
"""

from __future__ import annotations

from typing import Any

from drawing_extraction.synth.draw import Pen, Style
from drawing_extraction.synth.fonts import LIBERATION_MONO
from drawing_extraction.synth.plate import ISO_VOCABULARY, Plate
from drawing_extraction.synth.templates import plate_sheet
from drawing_extraction.synth.templates.iso_a3_v1 import projection_symbol_first_angle
from drawing_extraction.synth.templates.plate_sheet import (
    Forms,
    Layout,
    LayoutError,
    TitleBlock,
    fit_cap,
)

TEMPLATE_ID = "iso_a3_s1"
TEMPLATE_GROUP = "selection"
VOCABULARY = ISO_VOCABULARY
PAGE = (420.0, 297.0)
# 25 mm filing margin, 12 mm elsewhere: ink stays clear of the page edge under
# the +-2 degree scan rotation of degradation level 3 (spec P1.0c).
BORDER = (25.0, 12.0, 408.0, 285.0)

TB_W = 130.0
TB_X0 = BORDER[2] - TB_W
LABEL_W = 38.0
TB_ROW = 6.0
LABEL_CAP = 2.0
VALUE_CAP = 3.0
BOM_ROW = 6.0
BOM_CAP = 2.3
TIMES = "\u00d7"  # multiplication sign in counts and chamfers

__all__ = ["TEMPLATE_GROUP", "TEMPLATE_ID", "VOCABULARY", "LayoutError", "render"]


def draw_frame(pen: Pen, layout: Layout) -> None:
    x0, y0, x1, y1 = layout.border
    with pen.group("frame"):
        pen.rect(x0, y0, x1 - x0, y1 - y0, weight=pen.style.frame)


def draw_title_block(pen: Pen, layout: Layout, tb: TitleBlock) -> float:
    """Two-column list, label left and value right, read from the top down."""
    rows: list[tuple[str, str | None]] = [
        ("drawing no:", tb["drawing_number"]),
        ("title:", tb["title"]),
        ("revision:", tb["revision"]),
        ("date:", tb["date"]),
        ("sheet:", tb["sheet"]),
        ("scale:", tb["scale"]),
        ("units:", tb["units"]),
        ("material:", tb["material"]),
        ("gen. tolerances:", tb["general_tolerance"]),
        ("projection:", None),
    ]
    x, y = TB_X0, BORDER[1]
    top = y + len(rows) * TB_ROW
    value_w = TB_W - LABEL_W
    with pen.group("title-block"):
        for k, (label, value) in enumerate(rows):
            ry = top - (k + 1) * TB_ROW
            pen.rect(x, ry, LABEL_W, TB_ROW)
            pen.rect(x + LABEL_W, ry, value_w, TB_ROW)
            pen.text(x + 1.2, ry + 2.0, label, cap=LABEL_CAP, record=False)
            if label == "projection:":
                projection_symbol_first_angle(pen, x + LABEL_W + 4, ry + TB_ROW / 2)
            elif value:
                cap = fit_cap(pen, value, value_w - 3, VALUE_CAP)
                pen.text(x + LABEL_W + 1.5, ry + 1.5, value, cap=cap, record=False)
        pen.rect(x, y, TB_W, top - y, weight=pen.style.thick)
        pen.box(x, y, x + TB_W, top)
    return top


BOM_COLUMNS = (
    (10.0, "No.", "item"),
    (46.0, "Description", "description"),
    (32.0, "Part no.", "part_number"),
    (12.0, "Qty", "quantity"),
    (30.0, "Material", "material"),
)


def draw_bom(pen: Pen, layout: Layout, rows: list[dict[str, Any]], bottom: float) -> float:
    """Parts list above the title block, header on top, item 1 just below it."""
    if not rows:
        return bottom
    with pen.group("bom"):
        y = bottom
        lines: list[dict[str, Any] | None] = [*reversed(rows), None]
        for line in lines:
            x = TB_X0
            for w, label, key in BOM_COLUMNS:
                pen.rect(x, y, w, BOM_ROW)
                if line is None:
                    pen.text(x + 1.0, y + 1.9, label, cap=LABEL_CAP, record=False)
                elif line[key] is not None:
                    value = str(line[key])
                    cap = fit_cap(pen, value, w - 2.0, BOM_CAP)
                    pen.text(x + 1.0, y + 1.7, value, cap=cap, record=False)
                x += w
            y += BOM_ROW
        pen.rect(TB_X0, bottom, TB_W, y - bottom, weight=pen.style.thick)
        pen.box(TB_X0, bottom, TB_X0 + TB_W, y)
    return y


LAYOUT = Layout(
    page=PAGE,
    border=BORDER,
    tb_x0=TB_X0,
    draw_frame=draw_frame,
    draw_title_block=draw_title_block,
    draw_bom=draw_bom,
    style=Style(fonts=LIBERATION_MONO, thick=0.35, thin=0.18, frame=0.7, cap=3.0),
    forms=Forms(count_sign=TIMES, chamfer_sign=TIMES, count_space=False),
)


def render(plate: Plate) -> tuple[bytes, str]:
    return plate_sheet.render(plate, LAYOUT)
