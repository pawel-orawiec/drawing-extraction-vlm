"""Template `iso_a3_t1` (train only): the seen sheet with real-drawing conventions.

Spec P1.2r, phase 3, candidate (a). The sheet, lettering (DejaVu Sans), views
and parts list are those of `iso_a3_v1`; what changes is the content, in the
conventions of real CAD drawings seen on the real `dev` sheets:

- each sheet prints its values with 0 (as sampled), 1, 2 or 3 decimals, trailing
  zeros kept (`96.00`), tolerance values too;
- threads with a tolerance class in the designation (`M8x1.25 6H`, `M5x0.8 - 6H`);
- the general tolerance as an ISO 2768 reference or a decimals/angles table,
  labelled verbatim in reading order (spec P1.0f, labelling rule 3);
- redacted title-block cells drawn as black boxes and labelled `null`, and a
  `DRAWN BY` cell that is always redacted.

Every value is labelled as printed. The group `train_only` is refused for `dev`
and `test`, so no `dev`/`test` sheet ever uses this template. No held-out font
or layout is used.
"""

from __future__ import annotations

import dataclasses
import random
from decimal import Decimal
from typing import Any

from drawing_extraction.synth.draw import Pen
from drawing_extraction.synth.plate import ISO_VOCABULARY, Dim, Frame, Plate, dec
from drawing_extraction.synth.templates import plate_sheet
from drawing_extraction.synth.templates.iso_a3_v1 import (
    BORDER,
    PAGE,
    draw_bom,
    draw_frame,
    projection_symbol_first_angle,
)
from drawing_extraction.synth.templates.plate_sheet import (
    Layout,
    LayoutError,
    TitleBlock,
    fit_cap,
)

TEMPLATE_ID = "iso_a3_t1"
TEMPLATE_GROUP = "train_only"
VOCABULARY = ISO_VOCABULARY

TB_W = 180.0
TB_X0 = BORDER[2] - TB_W
TB_ROW = 10.0
GT_W = 60.0  # general-tolerance column at the left of the title block
LABEL_CAP = 1.8
VALUE_CAP = 3.5
TABLE_CAP = 2.2

# Places printed per sheet (0 = as sampled) and their weights; 2 is the CAD default.
PLACES = ((0, 2), (1, 2), (2, 5), (3, 1))
THREAD_CLASSES = ("6H", "6H", "6H", "6H", "7H", "6G", "5H")
REDACTABLE = ("drawing_number", "revision", "date", "sheet")
# (decimals ".X", ".XX" or "X." rows, angles) of a general-tolerance table.
TABLES = (
    (("0.5", "0.25", "0.125"), "0.5"),
    (("0.5", "0.2", "0.1"), "0.5"),
    (("1", "0.5", "0.25"), "1"),
    (("0.3", "0.1", "0.05"), "0.5"),
)
ISO_REFERENCES = ("ISO 2768-mK", "ISO 2768-fH", "ISO 2768-m", "ISO 2768-f")

__all__ = ["TEMPLATE_GROUP", "TEMPLATE_ID", "VOCABULARY", "LayoutError", "render", "restyle"]


# --------------------------------------------------------------------------
# Content
# --------------------------------------------------------------------------


def _places(value: str, places: int) -> str:
    """`value` printed with `places` decimals if that loses nothing, else as is."""
    if places == 0:
        return value
    exact = Decimal(value)
    shown = exact.quantize(Decimal(1).scaleb(-places))
    return dec(shown) if shown == exact else value


def _tolerance(tol: dict[str, str] | None, places: int) -> dict[str, str] | None:
    if tol is None:
        return None
    keys = {"symmetric": ("value",), "deviation": ("upper", "lower"), "limits": ("max", "min")}
    out = dict(tol)
    for key in keys.get(tol["type"], ()):
        out[key] = _places(tol[key], places)
    return out


def table_text(rows: tuple[str, str, str], angle: str) -> str:
    """The general-tolerance table in reading order, as labelled (rule 3)."""
    return f"X. +/- {rows[0]} X. +/- {angle} .X +/- {rows[1]} .XX +/- {rows[2]}"


def restyle(plate: Plate, rng: random.Random) -> Plate:
    """Real-drawing conventions on a sampled plate; the record follows the print."""
    places = rng.choices([p for p, _ in PLACES], weights=[w for _, w in PLACES])[0]
    changes: dict[str, Any] = {}
    for f in dataclasses.fields(plate):
        value = getattr(plate, f.name)
        if isinstance(value, Dim) and value.kind != "thread":
            changes[f.name] = dataclasses.replace(
                value,
                nominal=_places(value.nominal, places),
                tolerance=_tolerance(value.tolerance, places),
            )
        elif isinstance(value, Frame):
            changes[f.name] = dataclasses.replace(
                value, tolerance=_places(value.tolerance, max(places, 2) if places else 0)
            )
    out = dataclasses.replace(plate, **changes)
    out.title_block = dict(plate.title_block)
    out.absent = list(plate.absent)
    out.bom = list(plate.bom)
    out.redacted = list(plate.redacted)

    if out.threads is not None and out.threads.thread and rng.random() < 0.7:
        size = out.threads.nominal
        pitch = VOCABULARY.threads[int(size)]
        sep = rng.choice((" ", " ", " - "))
        designation = f"M{size}x{pitch}{sep}{rng.choice(THREAD_CLASSES)}"
        out.threads = dataclasses.replace(out.threads, thread=designation)

    if out.title_block.get("general_tolerance") is not None:
        r = rng.random()
        if r < 0.5:
            rows, angle = rng.choice(TABLES)
            out.title_block["general_tolerance"] = table_text(rows, angle)
        elif r < 0.8:
            out.title_block["general_tolerance"] = rng.choice(ISO_REFERENCES)

    present = [k for k in REDACTABLE if out.title_block.get(k) is not None]
    k = min(len(present), rng.choice((0, 1, 1, 2, 2, 3)))
    for name in rng.sample(present, k):
        out.title_block[name] = None
        out.redacted.append(name)
        if name not in out.absent:
            out.absent.append(name)
    return out


# --------------------------------------------------------------------------
# Title block
# --------------------------------------------------------------------------


def _black(pen: Pen, x: float, y: float, w: float, h: float) -> None:
    pen.polyline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True, fill=True)


def _cell(
    pen: Pen,
    x: float,
    y: float,
    w: float,
    label: str,
    value: str | None,
    redacted: bool = False,
) -> None:
    pen.rect(x, y, w, TB_ROW)
    pen.text(x + 1.2, y + TB_ROW - LABEL_CAP - 1.0, label, cap=LABEL_CAP, record=False)
    if redacted:
        _black(pen, x + 1.5, y + 1.2, w - 3.0, TB_ROW - LABEL_CAP - 3.0)
    elif value:
        cap = fit_cap(pen, value, w - 3, VALUE_CAP)
        pen.text(x + 1.5, y + 1.8, value, cap=cap, record=False)


def _general_tolerance(pen: Pen, x: float, y: float, h: float, value: str | None) -> None:
    pen.rect(x, y, GT_W, h)
    top = y + h
    pen.text(
        x + 1.2, top - LABEL_CAP - 1.0, "UNLESS OTHERWISE SPECIFIED", cap=LABEL_CAP, record=False
    )
    if value is None:
        return
    if not value.startswith("X. "):
        pen.text(
            x + 1.2, top - 2 * LABEL_CAP - 3.0, "GENERAL TOLERANCES:", cap=LABEL_CAP, record=False
        )
        cap = fit_cap(pen, value, GT_W - 3, VALUE_CAP)
        pen.text(x + 1.5, y + h / 2 - 3.0, value, cap=cap, record=False)
        return
    # Table: header row, then three rows; values drawn in reading order.
    tokens = value.split()
    cells = [" ".join(tokens[i : i + 3]) for i in range(0, len(tokens), 3)]
    row_h = (h - 2 * LABEL_CAP - 4.0) / 4
    half = GT_W / 2
    y_head = top - 2 * LABEL_CAP - 3.0 - row_h
    pen.text(x + 1.2, y_head + 1.0, "DECIMALS", cap=LABEL_CAP, record=False)
    pen.text(x + half + 1.2, y_head + 1.0, "ANGLES", cap=LABEL_CAP, record=False)
    pen.line(x, y_head + row_h, x + GT_W, y_head + row_h)
    pen.line(x + half, y, x + half, y_head + row_h)
    layout = [(0, 0), (0, 1), (1, 0), (2, 0)]  # (row, column) of each value in reading order
    for (row, column), text in zip(layout, cells, strict=True):
        ry = y_head - (row + 1) * row_h
        pen.line(x, ry + row_h, x + GT_W, ry + row_h)
        pen.text(x + column * half + 1.5, ry + 1.0, text, cap=TABLE_CAP, record=False)


def draw_title_block(pen: Pen, layout: Layout, tb: TitleBlock, redacted: frozenset[str]) -> float:
    x, y = TB_X0, BORDER[1]
    rx = x + GT_W
    with pen.group("title-block"):
        rows = [
            [
                (45, "DRAWING NO.", "drawing_number"),
                (15, "REV.", "revision"),
                (25, "SHEET", "sheet"),
                (35, "SCALE", "scale"),
            ],
            [
                (35, "DATE", "date"),
                (25, "UNITS", "units"),
                (25, "PROJECTION", ""),
                (35, "DRAWN BY", ""),
            ],
            [(120, "MATERIAL", "material")],
            [(120, "TITLE", "title")],
        ]
        for i, columns in enumerate(rows):
            cx = rx
            for w, label, key in columns:
                cy = y + i * TB_ROW
                if label == "DRAWN BY":
                    _cell(pen, cx, cy, w, label, None, redacted=True)
                elif label == "PROJECTION":
                    _cell(pen, cx, cy, w, label, None)
                    projection_symbol_first_angle(pen, cx + 5, cy + TB_ROW / 2 - 0.6)
                else:
                    _cell(pen, cx, cy, w, label, tb[key], redacted=key in redacted)
                cx += w
        top = y + len(rows) * TB_ROW
        _general_tolerance(pen, x, y, top - y, tb["general_tolerance"])
        pen.rect(x, y, TB_W, top - y, weight=pen.style.thick)
        pen.box(x, y, x + TB_W, top)
    return top


def render(plate: Plate) -> tuple[bytes, str]:
    redacted = frozenset(plate.redacted)

    def title_block(pen: Pen, layout: Layout, tb: TitleBlock) -> float:
        return draw_title_block(pen, layout, tb, redacted)

    layout = Layout(
        page=PAGE,
        border=BORDER,
        tb_x0=TB_X0,
        draw_frame=draw_frame,
        draw_title_block=title_block,
        draw_bom=draw_bom,
    )
    return plate_sheet.render(plate, layout)
