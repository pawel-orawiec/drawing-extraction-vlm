"""Template `asme_b_h1` (held out): ANSI B inch sheet, ASME Y14.5 conventions.

17 x 11 in, Liberation Sans 0.12 in lettering, lines 0.6 / 0.3 mm, inch
decimals without leading zero, `4X` counts, signed zero deviations,
third-angle projection, an ASME Y14.1-like title block with a general
tolerance block, and an ASME Y14.34-like parts list (spec P1.0b).
"""

from __future__ import annotations

from typing import Any

from drawing_extraction.synth.draw import DASH_CENTER, Pen, Style
from drawing_extraction.synth.fonts import LIBERATION
from drawing_extraction.synth.plate import INCH_VOCABULARY, Plate
from drawing_extraction.synth.templates import plate_sheet
from drawing_extraction.synth.templates.plate_sheet import (
    Forms,
    Layout,
    LayoutError,
    TitleBlock,
    fit_cap,
)

TEMPLATE_ID = "asme_b_h1"
TEMPLATE_GROUP = "held_out"
VOCABULARY = INCH_VOCABULARY
PAGE = (431.8, 279.4)  # ANSI B, 17 x 11 in
BORDER = (12.7, 12.7, 419.1, 266.7)  # 0.5 in

TB_W = 170.0
TB_X0 = BORDER[2] - TB_W
LABEL_CAP = 1.8
VALUE_CAP = 3.05
TITLE_CAP = 4.5
BOM_ROW = 6.5
BOM_CAP = 2.4
UNITS_NOTE = "UNLESS OTHERWISE SPECIFIED: DIMENSIONS ARE IN INCHES"

__all__ = ["TEMPLATE_GROUP", "TEMPLATE_ID", "VOCABULARY", "LayoutError", "render"]


def draw_frame(pen: Pen, layout: Layout) -> None:
    x0, y0, x1, y1 = layout.border
    with pen.group("frame"):
        pen.rect(x0, y0, x1 - x0, y1 - y0, weight=pen.style.frame)


def projection_symbol_third_angle(pen: Pen, x: float, cy: float) -> None:
    """Third-angle symbol: end view (circles) left, frustum side view right."""
    thin = pen.style.thin
    pen.circle(x + 2.4, cy, 2.4, weight=thin)
    pen.circle(x + 2.4, cy, 1.2, weight=thin)
    pen.polyline(
        [(x + 7, cy - 1.2), (x + 14, cy - 2.4), (x + 14, cy + 2.4), (x + 7, cy + 1.2)], closed=True
    )
    pen.line(x + 6, cy, x + 15, cy, dash=DASH_CENTER)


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
        pen.text(x + 1.5, y + 1.5, value, cap=fit_cap(pen, value, w - 3, cap), record=False)


def draw_title_block(pen: Pen, layout: Layout, tb: TitleBlock) -> float:
    x, y = TB_X0, BORDER[1]
    rows = [
        (
            8.0,
            [
                (36, "SCALE", tb["scale"]),
                (40, "DATE", tb["date"]),
                (24, "REV", tb["revision"]),
                (70, "SHEET", tb["sheet"]),
            ],
        ),
        (11.0, [(100, "DWG NO.", tb["drawing_number"]), (70, "MATERIAL", tb["material"])]),
        (12.0, [(120, "TITLE", tb["title"]), (50, "THIRD ANGLE PROJECTION", None)]),
    ]
    with pen.group("title-block"):
        cy = y
        for height, columns in rows:
            cx = x
            for w, label, value in columns:
                cap = TITLE_CAP if label == "TITLE" else VALUE_CAP
                _cell(pen, cx, cy, w, height, label, value, cap)
                if label.endswith("PROJECTION"):
                    projection_symbol_third_angle(pen, cx + 18, cy + height / 2 - 1.5)
                cx += w
            cy += height
        # General-tolerance block (always states the units).
        height = 12.0
        pen.rect(x, cy, TB_W, height)
        pen.text(x + 1.0, cy + height - LABEL_CAP - 0.8, UNITS_NOTE, cap=LABEL_CAP, record=False)
        pen.text(x + 1.0, cy + 1.6, "TOLERANCES:", cap=LABEL_CAP, record=False)
        if tb["general_tolerance"]:
            value = tb["general_tolerance"]
            cap = fit_cap(pen, value, TB_W - 24, VALUE_CAP)
            pen.text(x + 22.0, cy + 1.5, value, cap=cap, record=False)
        cy += height
        pen.rect(x, y, TB_W, cy - y, weight=pen.style.thick)
        pen.box(x, y, x + TB_W, cy)
    return cy


BOM_COLUMNS = (
    (16.0, "QTY REQD", "quantity"),
    (46.0, "PART OR IDENTIFYING NO.", "part_number"),
    (56.0, "NOMENCLATURE OR DESCRIPTION", "description"),
    (34.0, "MATERIAL", "material"),
    (18.0, "FIND NO.", "item"),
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
                    cap = fit_cap(pen, label, w - 2.0, LABEL_CAP)
                    pen.text(x + 1.0, y + 2.0, label, cap=cap, record=False)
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
    style=Style(fonts=LIBERATION, thick=0.6, thin=0.3, frame=0.8, cap=3.05),
    forms=Forms(leading_zero=False, count_sign="X", chamfer_sign=" X ", signed_zero=True),
    mm_per_unit=25.4,
)


def render(plate: Plate) -> tuple[bytes, str]:
    return plate_sheet.render(plate, LAYOUT)
