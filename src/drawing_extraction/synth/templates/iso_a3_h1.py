"""Template `iso_a3_h1` (held out): ISO sheet in a style never used for train/dev.

Sloped Noto Sans Italic lettering (ISO 3098 type B), line group 0.7, decimal
comma, an ISO 7200-like title block in sentence case, a parts list with
Pos. / Qty / Description / Part no. / Material, and zone ticks on the frame
(spec P1.0b). Content comes from the ISO vocabulary; first-angle projection.
"""

from __future__ import annotations

from typing import Any

from drawing_extraction.synth.draw import Pen, Style
from drawing_extraction.synth.fonts import NOTO_ITALIC
from drawing_extraction.synth.plate import ISO_VOCABULARY, Plate
from drawing_extraction.synth.templates import plate_sheet
from drawing_extraction.synth.templates.iso_a3_v1 import projection_symbol_first_angle
from drawing_extraction.synth.templates.plate_sheet import (
    Forms,
    Layout,
    LayoutError,
    TitleBlock,
    centring_marks,
    fit_cap,
)

TEMPLATE_ID = "iso_a3_h1"
TEMPLATE_GROUP = "held_out"
VOCABULARY = ISO_VOCABULARY
PAGE = (420.0, 297.0)
BORDER = (20.0, 10.0, 410.0, 287.0)
ZONE = 50.0  # ISO 5457 grid pitch on A3

TB_W = 180.0
TB_X0 = BORDER[2] - TB_W
LABEL_CAP = 1.8
VALUE_CAP = 3.5
TITLE_CAP = 5.0
BOM_ROW = 6.5
BOM_CAP = 2.5

__all__ = ["TEMPLATE_GROUP", "TEMPLATE_ID", "VOCABULARY", "LayoutError", "render"]


def draw_frame(pen: Pen, layout: Layout) -> None:
    x0, y0, x1, y1 = layout.border
    with pen.group("frame"):
        pen.rect(x0, y0, x1 - x0, y1 - y0, weight=pen.style.frame)
        centring_marks(pen, layout.border)
        # Zone ticks every 50 mm from the centring marks, without zone letters.
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for k in range(1, 5):
            for x in (cx - k * ZONE, cx + k * ZONE):
                if x0 < x < x1:
                    pen.line(x, y0, x, y0 - 4)
                    pen.line(x, y1, x, y1 + 4)
            for y in (cy - k * ZONE, cy + k * ZONE):
                if y0 < y < y1:
                    pen.line(x0, y, x0 - 4, y)
                    pen.line(x1, y, x1 + 4, y)


def _cell(
    pen: Pen,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    value: str | None,
    cap: float = VALUE_CAP,
) -> None:
    pen.rect(x, y, w, h)
    pen.text(x + 1.0, y + h - LABEL_CAP - 0.8, label, cap=LABEL_CAP, record=False)
    if value:
        pen.text(x + 2.0, y + 1.6, value, cap=fit_cap(pen, value, w - 4, cap), record=False)


def draw_title_block(pen: Pen, layout: Layout, tb: TitleBlock) -> float:
    """ISO 7200-like block: identification row, title row, material/tolerance row."""
    x, y = TB_X0, BORDER[1]
    rows = [
        (
            9.0,
            [
                (64, "Identification number", tb["drawing_number"]),
                (16, "Rev.", tb["revision"]),
                (30, "Date of issue", tb["date"]),
                (20, "Sheet", tb["sheet"]),
                (25, "Scale", tb["scale"]),
                (25, "Units", tb["units"]),
            ],
        ),
        (13.0, [(130, "Title", tb["title"]), (50, "Projection method", None)]),
        (
            9.0,
            [(90, "Material", tb["material"]), (90, "General tolerances", tb["general_tolerance"])],
        ),
    ]
    with pen.group("title-block"):
        cy = y
        for height, columns in rows:
            cx = x
            for w, label, value in columns:
                cap = TITLE_CAP if label == "Title" else VALUE_CAP
                _cell(pen, cx, cy, w, height, label, value, cap)
                if label == "Projection method":
                    projection_symbol_first_angle(pen, cx + 18, cy + height / 2 - 1.2)
                cx += w
            cy += height
        pen.rect(x, y, TB_W, cy - y, weight=pen.style.thick)
        pen.box(x, y, x + TB_W, cy)
    return cy


BOM_COLUMNS = (
    (12.0, "Pos.", "item"),
    (14.0, "Qty", "quantity"),
    (70.0, "Description", "description"),
    (48.0, "Part no.", "part_number"),
    (36.0, "Material", "material"),
)


def draw_bom(pen: Pen, layout: Layout, rows: list[dict[str, Any]], bottom: float) -> float:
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
                    pen.text(x + 1.0, y + 2.0, label, cap=LABEL_CAP, record=False)
                elif line[key] is not None:
                    value = str(line[key])
                    cap = fit_cap(pen, value, w - 2.4, BOM_CAP)
                    pen.text(x + 1.2, y + 1.8, value, cap=cap, record=False)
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
    style=Style(fonts=NOTO_ITALIC, thick=0.7, thin=0.35, frame=1.0, cap=3.5),
    forms=Forms(decimal_comma=True),
)


def render(plate: Plate) -> tuple[bytes, str]:
    return plate_sheet.render(plate, LAYOUT)
