"""Template `iso_a3_v1` (seen): A3 landscape ISO sheet with a plate in two views.

ISO 5457 frame, 3-row title block with upper-case labels, parts list with the
header at the bottom, DejaVu Sans lettering, line group 0.5, decimal point,
first-angle projection (spec P1.0a).
"""

from __future__ import annotations

from typing import Any

from drawing_extraction.synth.draw import DASH_CENTER, Pen
from drawing_extraction.synth.plate import ISO_VOCABULARY, Plate
from drawing_extraction.synth.templates import plate_sheet
from drawing_extraction.synth.templates.plate_sheet import (
    Layout,
    LayoutError,
    TitleBlock,
    centring_marks,
    fit_cap,
)

TEMPLATE_ID = "iso_a3_v1"
TEMPLATE_GROUP = "seen"
VOCABULARY = ISO_VOCABULARY
PAGE = (420.0, 297.0)
BORDER = (20.0, 10.0, 410.0, 287.0)  # ISO 5457: 20 mm filing margin, 10 mm elsewhere

TB_W = 180.0
TB_X0 = BORDER[2] - TB_W
TB_ROW = 10.0
BOM_ROW = 7.0
LABEL_CAP = 1.8
VALUE_CAP = 3.5
BOM_CAP = 2.5

__all__ = ["TEMPLATE_GROUP", "TEMPLATE_ID", "VOCABULARY", "LayoutError", "render"]


def draw_frame(pen: Pen, layout: Layout) -> None:
    x0, y0, x1, y1 = layout.border
    with pen.group("frame"):
        pen.rect(x0, y0, x1 - x0, y1 - y0, weight=pen.style.frame)
        centring_marks(pen, layout.border)


def _cell(
    pen: Pen, x: float, y: float, w: float, label: str, value: str | None, cap: float
) -> None:
    pen.rect(x, y, w, TB_ROW)
    pen.text(x + 1.2, y + TB_ROW - LABEL_CAP - 1.0, label, cap=LABEL_CAP, record=False)
    if value:
        pen.text(x + 1.5, y + 1.8, value, cap=fit_cap(pen, value, w - 3, cap), record=False)


def projection_symbol_first_angle(pen: Pen, x: float, cy: float) -> None:
    """ISO 5456-2 first-angle symbol: frustum side view left, end view right."""
    thin = pen.style.thin
    pen.polyline([(x, cy - 1.2), (x + 7, cy - 2.4), (x + 7, cy + 2.4), (x, cy + 1.2)], closed=True)
    pen.line(x - 1, cy, x + 8, cy, dash=DASH_CENTER)
    pen.circle(x + 13, cy, 2.4, weight=thin)
    pen.circle(x + 13, cy, 1.2, weight=thin)


def draw_title_block(pen: Pen, layout: Layout, tb: TitleBlock) -> float:
    """Draw the title block; return its top edge."""
    x, y = TB_X0, BORDER[1]
    with pen.group("title-block"):
        cells = [
            [
                (70, "DRAWING NO.", tb["drawing_number"]),
                (20, "REV.", tb["revision"]),
                (20, "SHEET", tb["sheet"]),
                (35, "DATE", tb["date"]),
                (35, "SCALE", tb["scale"]),
            ],
            [(110, "TITLE", tb["title"]), (35, "UNITS", tb["units"]), (35, "PROJECTION", None)],
            [(90, "MATERIAL", tb["material"]), (90, "GENERAL TOLERANCES", tb["general_tolerance"])],
        ]
        for row, columns in enumerate(cells):
            cx = x
            for w, label, value in columns:
                _cell(pen, cx, y + row * TB_ROW, w, label, value, VALUE_CAP)
                if label == "PROJECTION":
                    projection_symbol_first_angle(pen, cx + 9, y + row * TB_ROW + TB_ROW / 2 - 0.6)
                cx += w
        top = y + len(cells) * TB_ROW
        pen.rect(x, y, TB_W, top - y, weight=pen.style.thick)
        pen.box(x, y, x + TB_W, top)
    return top


BOM_COLUMNS = (
    (14.0, "ITEM", "item"),
    (48.0, "PART NUMBER", "part_number"),
    (68.0, "DESCRIPTION", "description"),
    (15.0, "QTY", "quantity"),
    (35.0, "MATERIAL", "material"),
)


def draw_bom(pen: Pen, layout: Layout, rows: list[dict[str, Any]], bottom: float) -> float:
    """Parts list above the title block, header at the bottom (ISO 7573); return top."""
    if not rows:
        return bottom
    with pen.group("bom"):
        y = bottom
        lines: list[dict[str, Any] | None] = [None, *rows]
        for line in lines:
            x = TB_X0
            for w, label, key in BOM_COLUMNS:
                pen.rect(x, y, w, BOM_ROW)
                if line is None:
                    pen.text(x + 1.2, y + 2.2, label, cap=LABEL_CAP, record=False)
                elif line[key] is not None:
                    value = str(line[key])
                    cap = fit_cap(pen, value, w - 2.4, BOM_CAP)
                    pen.text(x + 1.2, y + 2.0, value, cap=cap, record=False)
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
)


def render(plate: Plate) -> tuple[bytes, str]:
    return plate_sheet.render(plate, LAYOUT)
