"""Plate sheet renderer shared by all templates (specs P1.0a, P1.0b).

Layout: main view at the left with vertical dimensions on its left and
horizontal dimensions below; side view to its right; a column of leader notes
(feature callouts, tolerance frames, surface texture) at the right; parts list
and title block at the bottom right. A template supplies a `Layout`: page,
frame, scales, `Style`, printed number `Forms`, title block and parts list.
"""

from __future__ import annotations

import io
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas

from drawing_extraction.iso_symbols import (
    DEGREE,
    DIAMETER,
    GDT_SYMBOL,
    MATERIAL_CONDITION_SYMBOL,
    PLUS_MINUS,
)
from drawing_extraction.synth.draw import (
    DASH_CENTER,
    DASH_HIDDEN,
    DimText,
    Pen,
    Style,
    collisions,
    datum_symbol,
    dim_text_size,
    draw_dim_text,
    feature_control_frame,
    horizontal_dim,
    surface_symbol,
    surface_symbol_width,
    vertical_dim,
    vertical_dim_text_width,
)
from drawing_extraction.synth.plate import Dim, Finish, Frame, Plate

TitleBlock = dict[str, str | None]


class LayoutError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Printed forms
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Forms:
    """How a template prints canonical decimals, counts, chamfers and deviations.

    The defaults are ISO 129-1 as drawn by the seen template: decimal point,
    leading zero, `4x`, `1x45°`, a zero deviation printed as a bare `0`.
    """

    decimal_comma: bool = False
    leading_zero: bool = True
    count_sign: str = "x"
    chamfer_sign: str = "x"
    signed_zero: bool = False  # ASME inch: "+.000" / "-.000" instead of "0"
    count_space: bool = True  # "4x ⌀9"; False prints "4x⌀9" (selection template)

    def num(self, value: str) -> str:
        text = value
        if not self.leading_zero:
            if text.startswith("0."):
                text = text[1:]
            elif text.startswith("-0."):
                text = "-" + text[2:]
        return text.replace(".", ",") if self.decimal_comma else text

    def count(self, n: int) -> str:
        if n <= 1:
            return ""
        return f"{n}{self.count_sign}" + (" " if self.count_space else "")

    def chamfer(self, size: str, angle: str) -> str:
        return f"{self.num(size)}{self.chamfer_sign}{angle}{DEGREE}"

    def deviation(self, value: str, position: str) -> str:
        """A stacked deviation: zero unsigned (ISO) or signed by position (ASME)."""
        if value.startswith("-"):
            return self.num(value)
        if set(value) <= {"0", "."}:
            if not self.signed_zero:
                return self.num(value)
            return ("+" if position == "upper" else "-") + self.num(value)
        return "+" + self.num(value)

    def finish(self, f: Finish) -> str:
        return f"{f.parameter} {self.num(f.value)}"


def dim_text(d: Dim, forms: Forms) -> DimText:
    prefix = forms.count(d.count)
    symbol = {"diameter": DIAMETER, "radius": "R"}.get(d.kind, "")
    tol = d.tolerance
    if tol is not None and tol["type"] == "limits":
        stacked = (forms.num(tol["max"]), forms.num(tol["min"]))
        return DimText(prefix + symbol, stacked=stacked, boxed=d.boxed)
    if d.kind == "thread":
        assert d.thread is not None
        main = prefix + d.thread
    elif d.kind == "chamfer":
        assert d.angle is not None
        main = prefix + forms.chamfer(d.nominal, d.angle)
    else:
        main = prefix + symbol + forms.num(d.nominal)
    suffix, stacked_dev = "", None
    if tol is not None:
        if tol["type"] == "symmetric":
            suffix = f" {PLUS_MINUS}{forms.num(tol['value'])}"
        elif tol["type"] == "fit":
            suffix = f" {tol['designation']}"
        elif tol["type"] == "deviation":
            stacked_dev = (
                forms.deviation(tol["upper"], "upper"),
                forms.deviation(tol["lower"], "lower"),
            )
    return DimText(main, suffix, stacked_dev, boxed=d.boxed)


def frame_cells(f: Frame, forms: Forms) -> list[str]:
    zone = DIAMETER if f.diameter_zone else ""
    modifier = MATERIAL_CONDITION_SYMBOL[f.material_condition] if f.material_condition else ""
    tolerance = f"{zone}{forms.num(f.tolerance)}" + (f" {modifier}" if modifier else "")
    return [GDT_SYMBOL[f.characteristic], tolerance, *f.datums]


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    page: tuple[float, float]  # mm
    border: tuple[float, float, float, float]  # drawing frame x0, y0, x1, y1
    tb_x0: float  # left edge of the title block / parts list stack
    draw_frame: Callable[[Pen, Layout], None]
    draw_title_block: Callable[[Pen, Layout, TitleBlock], float]  # returns its top
    draw_bom: Callable[[Pen, Layout, list[dict[str, Any]], float], float]  # returns top
    style: Style = field(default_factory=Style)
    forms: Forms = field(default_factory=Forms)
    scales: tuple[tuple[str, float], ...] = (("2:1", 2.0), ("1:1", 1.0), ("1:2", 0.5), ("1:5", 0.2))
    mm_per_unit: float = 1.0  # 25.4 for inch drawings


def fit_cap(pen: Pen, text: str, width: float, cap: float) -> float:
    natural = pen.text_width(text, cap)
    return cap if natural <= width else cap * width / natural


def centring_marks(pen: Pen, border: tuple[float, float, float, float]) -> None:
    x0, y0, x1, y1 = border
    for x, y, dx, dy in (
        ((x0 + x1) / 2, y0, 0, -1),
        ((x0 + x1) / 2, y1, 0, 1),
        (x0, (y0 + y1) / 2, -1, 0),
        (x1, (y0 + y1) / 2, 1, 0),
    ):
        pen.line(x, y, x + dx * 5, y + dy * 5, weight=pen.style.frame)


# --------------------------------------------------------------------------
# Views and annotations
# --------------------------------------------------------------------------


@dataclass
class Note:
    """A leader note in the right-hand column."""

    group: str
    target: tuple[float, float]
    text: DimText | None = None
    frame: Frame | None = None
    finish: Finish | None = None


def _free_spot(occupied: list[float], low: float, high: float, clearance: float) -> float | None:
    """Midpoint of the widest gap in [low, high] between occupied coordinates."""
    points = sorted({low, high, *(p for p in occupied if low < p < high)})
    best, best_gap = None, 0.0
    for a, b in itertools.pairwise(points):
        if b - a > best_gap:
            best, best_gap = (a + b) / 2, b - a
    return best if best_gap >= 2 * clearance else None


def _outline(pen: Pen, plate: Plate, ox: float, oy: float, s: float) -> None:
    w, h = float(plate.width.value) * s, float(plate.height.value) * s
    corner = plate.corner
    c = float(corner.value) * s if corner else 0.0
    thick = pen.style.thick
    if corner is None:
        pen.rect(ox, oy, w, h, weight=thick)
    elif corner.kind == "chamfer":
        pts = [
            (ox + c, oy),
            (ox + w - c, oy),
            (ox + w, oy + c),
            (ox + w, oy + h - c),
            (ox + w - c, oy + h),
            (ox + c, oy + h),
            (ox, oy + h - c),
            (ox, oy + c),
        ]
        pen.polyline(pts, weight=thick, closed=True)
    else:
        pen.line(ox + c, oy, ox + w - c, oy, weight=thick)
        pen.line(ox + w, oy + c, ox + w, oy + h - c, weight=thick)
        pen.line(ox + w - c, oy + h, ox + c, oy + h, weight=thick)
        pen.line(ox, oy + h - c, ox, oy + c, weight=thick)
        for cx, cy, start in (
            (ox + w - c, oy + c, 270),
            (ox + w - c, oy + h - c, 0),
            (ox + c, oy + h - c, 90),
            (ox + c, oy + c, 180),
        ):
            pen.arc(cx, cy, c, start, 90)
    for x1, y1, x2, y2 in (
        (ox, oy, ox + w, oy),
        (ox + w, oy, ox + w, oy + h),
        (ox, oy + h, ox + w, oy + h),
        (ox, oy, ox, oy + h),
    ):
        pen.record_segment(x1, y1, x2, y2)


def _centre_mark(pen: Pen, x: float, y: float, r: float) -> None:
    ext = r + 2.5
    pen.line(x - ext, y, x + ext, y, dash=DASH_CENTER)
    pen.line(x, y - ext, x, y + ext, dash=DASH_CENTER)


def _on_circle(x: float, y: float, r: float, degrees: float) -> tuple[float, float]:
    a = math.radians(degrees)
    return x + r * math.cos(a), y + r * math.sin(a)


def draw_sheet(
    plate: Plate, scale: float, tb: TitleBlock, layout: Layout
) -> tuple[bytes, list[str]]:
    """Render the sheet; return the PDF and the list of layout problems."""
    BORDER, TB_X0, forms = layout.border, layout.tb_x0, layout.forms
    buffer = io.BytesIO()
    canvas = Canvas(
        buffer, pagesize=(layout.page[0] * mm, layout.page[1] * mm), invariant=1, pageCompression=1
    )
    pen = Pen(canvas, layout.style)
    DATUM_REACH, DATUM_BOX = pen.style.datum_reach, pen.style.datum_box
    layout.draw_frame(pen, layout)
    stack_top = layout.draw_bom(pen, layout, plate.bom, layout.draw_title_block(pen, layout, tb))

    s = scale if layout.mm_per_unit == 1.0 else scale * layout.mm_per_unit
    W, H, T = (float(d.value) for d in (plate.width, plate.height, plate.thickness))
    e = float(plate.hole_margin)
    hole_r = float(plate.holes.value) / 2 if plate.holes else 0.0
    bore_r = float(plate.bore.value) / 2 if plate.bore else 0.0
    chamfer_c = float(plate.bore_chamfer.value) if plate.bore_chamfer else 0.0
    thread_r = float(plate.threads.value) / 2 if plate.threads else 0.0
    pitch = float(plate.thread_pitch.value) if plate.thread_pitch else 0.0
    holes = [(e, e), (W - e, e), (e, H - e), (W - e, H - e)] if plate.holes else []
    threads = [(W / 2 - pitch / 2, H / 2), (W / 2 + pitch / 2, H / 2)] if plate.threads else []
    datums = set(plate.datums())

    # Horizontal dimensions below the main view, inner to outer, as (x1, x2, dim)
    # in part coordinates. Extension lines start at the outline; the centre lines
    # of dimensioned features are carried to it (ISO 129-1). The bore position is
    # innermost because its extension line runs down the centre, where the
    # symmetric pitch dimensions put their text.
    bottom: list[tuple[float, float, Dim]] = []
    if plate.bore_x:
        bottom.append((0, W / 2, plate.bore_x))
    if plate.thread_pitch:
        bottom.append((threads[0][0], threads[1][0], plate.thread_pitch))
    if plate.hole_pitch_x:
        bottom.append((e, W - e, plate.hole_pitch_x))
    bottom.append((0, W, plate.width))

    # Vertical dimensions left of the main view, inner to outer, as (y1, y2, dim).
    left: list[tuple[float, float, Dim]] = []
    if plate.bore_y:
        left.append((0, H / 2, plate.bore_y))
    if plate.hole_pitch_y:
        left.append((e, H - e, plate.hole_pitch_y))
    left.append((0, H, plate.height))

    gap_bottom = DATUM_REACH + 3 if "C" in datums else 6.0
    gap_left = DATUM_REACH + 3 if "B" in datums else 6.0
    texts_b = [dim_text(d, forms) for *_, d in bottom]
    heights_b = [sum(dim_text_size(pen, t)[1:]) + 1.0 for t in texts_b]
    offsets_b, depth = [], gap_bottom
    for k, height in enumerate(heights_b):
        depth += height + (0 if k == 0 else 4.0)
        offsets_b.append(depth)
    texts_l = [dim_text(d, forms) for *_, d in left]
    widths_l = [vertical_dim_text_width(pen, t) for t in texts_l]
    offsets_l, reach = [], gap_left
    for width in widths_l:
        offsets_l.append(reach)
        reach += width + 4.0
    side_text = dim_text(plate.thickness, forms)
    side_depth = 6.0 + sum(dim_text_size(pen, side_text)[1:]) + 1.0

    vx = BORDER[0] + 4.0 + reach
    vy = BORDER[1] + 6.0 + max(depth, side_depth)
    sx = vx + W * s + 20.0
    side_right = sx + T * s + (DATUM_REACH if "A" in datums else 0.0)
    if side_right + 3 > TB_X0 or vx + W * s + 3 > TB_X0:
        vy = max(vy, stack_top + 6.0 + max(depth, side_depth))

    def to_main(x: float, y: float) -> tuple[float, float]:
        return vx + x * s, vy + y * s

    # Main view.
    with pen.group("view-main"):
        _outline(pen, plate, vx, vy, s)
        for x, y in holes:
            px, py = to_main(x, y)
            pen.circle(px, py, hole_r * s)
            _centre_mark(pen, px, py, hole_r * s)
        if plate.bore:
            px, py = to_main(W / 2, H / 2)
            pen.circle(px, py, bore_r * s)
            if chamfer_c:
                pen.circle(px, py, (bore_r + chamfer_c) * s)
            _centre_mark(pen, px, py, (bore_r + chamfer_c) * s)
        for x, y in threads:  # ISO 6410: minor diameter thick, major as 3/4 thin arc
            px, py = to_main(x, y)
            pen.circle(px, py, thread_r * 0.85 * s)
            pen.arc(px, py, thread_r * s, 0, 270, weight=pen.style.thin)
            _centre_mark(pen, px, py, thread_r * s)
        # Centre lines of dimensioned features, carried to the outline.
        down = [(W / 2, H / 2)] if plate.bore_x else []
        down += threads + [(x, y) for x, y in holes if y < H / 2]
        for x, y in down:
            pen.line(*to_main(x, y), *to_main(x, 0), dash=DASH_CENTER)
        across = [(W / 2, H / 2)] if plate.bore_y else []
        across += [(x, y) for x, y in holes if x < W / 2]
        for x, y in across:
            pen.line(*to_main(x, y), *to_main(0, y), dash=DASH_CENTER)

    for k, ((x1, x2, _), offset) in enumerate(zip(bottom, offsets_b, strict=True)):
        with pen.group(f"dim-bottom-{k}"):
            horizontal_dim(pen, vx + x1 * s, vx + x2 * s, vy, vy, vy - offset, texts_b[k])
    for k, ((y1, y2, _), offset) in enumerate(zip(left, offsets_l, strict=True)):
        with pen.group(f"dim-left-{k}"):
            vertical_dim(pen, vy + y1 * s, vy + y2 * s, vx, vx, vx - offset, texts_l[k])

    if "B" in datums:
        ys = [0.0, H, H / 2, e, H - e]
        spot = _free_spot([y * s for y in ys], 0.0, H * s, DATUM_BOX / 2 + 1.5)
        with pen.group("datum-B"):
            if spot is None:
                pen.box(vx - 1, vy, vx, vy + H * s)  # forces a layout rejection
            else:
                datum_symbol(pen, vx, vy + spot, -1, 0, "B")
    if "C" in datums:
        xs = [0.0, W, W / 2, e, W - e, *(x for x, _ in threads)]
        spot = _free_spot([x * s for x in xs], 0.0, W * s, DATUM_BOX / 2 + 1.5)
        with pen.group("datum-C"):
            if spot is None:
                pen.box(vx, vy - 1, vx + W * s, vy)
            else:
                datum_symbol(pen, vx + spot, vy, 0, -1, "C")

    # Side view, placed to the right of the main view.
    with pen.group("view-side"):
        pen.rect(sx, vy, T * s, H * s, weight=pen.style.thick)
        for edge in ((sx, vy, sx + T * s, vy), (sx, vy + H * s, sx + T * s, vy + H * s)):
            pen.record_segment(*edge)
        pen.record_segment(sx, vy, sx, vy + H * s)
        pen.record_segment(sx + T * s, vy, sx + T * s, vy + H * s)
        bands = [(y, hole_r) for y in sorted({e, H - e})] if holes else []
        if plate.bore:
            bands.append((H / 2, bore_r))
        elif threads:
            bands.append((H / 2, thread_r * 0.85))
        for y, r in bands:
            for yy in (y - r, y + r):
                pen.line(sx, vy + yy * s, sx + T * s, vy + yy * s, dash=DASH_HIDDEN)
            pen.line(sx - 2.5, vy + y * s, sx + T * s + 2.5, vy + y * s, dash=DASH_CENTER)
    with pen.group("dim-side"):
        horizontal_dim(pen, sx, sx + T * s, vy, vy, vy - side_depth, side_text)
    if "A" in datums:
        with pen.group("datum-A"):
            datum_symbol(pen, sx + T * s, vy + 0.3 * H * s, 1, 0, "A")

    # Leader notes.
    notes: list[Note] = []
    if plate.holes:
        x, y = to_main(W - e, H - e)
        notes.append(
            Note(
                "note-holes",
                _on_circle(x, y, hole_r * s, 45),
                dim_text(plate.holes, forms),
                plate.hole_frame,
            )
        )
    if plate.threads:
        x, y = to_main(*threads[1])
        notes.append(
            Note(
                "note-threads",
                _on_circle(x, y, thread_r * s, 45),
                dim_text(plate.threads, forms),
            )
        )
    if plate.bore:
        x, y = to_main(W / 2, H / 2)
        notes.append(
            Note(
                "note-bore",
                _on_circle(x, y, bore_r * s, 60),
                dim_text(plate.bore, forms),
                plate.bore_frame,
                plate.bore_finish,
            )
        )
        if plate.bore_chamfer:
            target = _on_circle(x, y, (bore_r + chamfer_c) * s, 20)
            notes.append(Note("note-bore-chamfer", target, dim_text(plate.bore_chamfer, forms)))
    if plate.corner:
        c = float(plate.corner.value)
        if plate.corner.kind == "radius":
            target = _on_circle(*to_main(W - c, H - c), c * s, 45)
        else:
            target = to_main(W - c / 2, H - c / 2)
        notes.append(Note("note-corner", target, dim_text(plate.corner, forms)))
    if plate.face_flatness:
        notes.append(
            Note("note-flatness", (sx + T * s, vy + 0.8 * H * s), frame=plate.face_flatness)
        )
    if plate.face_finish:
        notes.append(
            Note("note-face-finish", (sx + T * s, vy + 0.55 * H * s), finish=plate.face_finish)
        )
    if plate.face_parallelism:
        notes.append(Note("note-parallelism", (sx, vy + 0.9 * H * s), frame=plate.face_parallelism))
    notes.sort(key=lambda n: -n.target[1])

    nx = max(side_right, sx + T * s) + 10.0
    # Centre the column on the top of the views, inside the frame and above the
    # parts list / general surface symbol.
    total = sum(_note_height(pen, note) for note in notes)
    cursor = min(BORDER[3] - 5.0, max(vy + H * s + total / 2, stack_top + 16.0 + total))
    for note in notes:
        with pen.group(note.group):
            cursor = _draw_note(pen, note, nx, cursor, forms)

    if plate.general_finish:
        with pen.group("general-finish"):
            general = forms.finish(plate.general_finish)
            x = BORDER[2] - 4.0 - surface_symbol_width(pen, general)
            surface_symbol(
                pen,
                x + pen.style.surface_short * math.tan(math.radians(30)),
                stack_top + 3.0,
                general,
            )

    canvas.showPage()
    canvas.save()
    return buffer.getvalue(), collisions(pen.boxes, BORDER)


def _note_height(pen: Pen, note: Note) -> float:
    """Vertical space `_draw_note` uses, including the gap to the next note."""
    SURFACE_LONG, FCF_HEIGHT = pen.style.surface_long, pen.style.fcf_height
    height = 0.0
    if note.text is not None:
        _, above, below = dim_text_size(pen, note.text)
        height = above + below + 0.6
        if note.finish is not None:
            height = max(height, SURFACE_LONG + 0.5)
    elif note.finish is not None:
        height = SURFACE_LONG + 0.5
    if note.frame is not None:
        height += 1.0 + FCF_HEIGHT
    return height + 5.0


def _draw_note(pen: Pen, note: Note, nx: float, top: float, forms: Forms) -> float:
    """Draw one note with its top at `top`; return the top of the next note."""
    SURFACE_SHORT, SURFACE_LONG = pen.style.surface_short, pen.style.surface_long
    FCF_HEIGHT = pen.style.fcf_height
    t30 = math.tan(math.radians(30))
    anchor: tuple[float, float] | None = None
    y = top
    if note.text is not None:
        width, above, below = dim_text_size(pen, note.text)
        needed = above + below + 0.6
        if note.finish is not None:
            needed = max(needed, SURFACE_LONG + 0.5)
        shoulder_y = top - needed
        draw_dim_text(pen, nx, shoulder_y + 0.6 + below, note.text)
        pen.line(nx - 3.0, shoulder_y, nx + width, shoulder_y, record=True)
        if note.finish is not None:
            surface_symbol(
                pen, nx + width + 4.0 + SURFACE_SHORT * t30, shoulder_y, forms.finish(note.finish)
            )
        anchor = (nx - 3.0, shoulder_y)
        y = shoulder_y
    elif note.finish is not None:
        tip_y = top - SURFACE_LONG - 0.5
        pen.line(nx - 3.0, tip_y, nx + 2.0, tip_y, record=True)
        surface_symbol(pen, nx + 2.0, tip_y, forms.finish(note.finish))
        anchor = (nx - 3.0, tip_y)
        y = tip_y
    if note.frame is not None:
        fy = y - 1.0 - FCF_HEIGHT
        feature_control_frame(pen, nx, fy, frame_cells(note.frame, forms))
        if anchor is None:
            anchor = (nx - 3.0, fy + FCF_HEIGHT / 2)
            pen.line(nx - 3.0, anchor[1], nx, anchor[1], record=True)
        y = fy
    if anchor is None:
        raise ValueError(f"note {note.group} has nothing to draw")
    fx, fy_ = note.target
    pen.line(fx, fy_, anchor[0], anchor[1], record=True)
    pen.arrow(fx, fy_, fx - anchor[0], fy_ - anchor[1])
    return y - 5.0


def render(plate: Plate, layout: Layout) -> tuple[bytes, str]:
    """Try drawing scales in order; return the first collision-free PDF and its scale."""
    problems: list[str] = []
    for label, factor in layout.scales:
        tb = {**plate.title_block, "scale": label}
        pdf, problems = draw_sheet(plate, factor, tb, layout)
        if not problems:
            return pdf, label
    raise LayoutError("; ".join(problems[:5]))
