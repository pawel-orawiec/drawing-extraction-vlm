"""Template `iso_a3_v1`: A3 landscape ISO sheet with a plate in two views.

Layout (spec P1.0a): main view at the left with vertical dimensions on its left
and horizontal dimensions below; first-angle side view to its right; a column
of leader notes (feature callouts, tolerance frames, surface texture) at the
right; parts list and title block at the bottom right.
"""

from __future__ import annotations

import io
import itertools
import math
from dataclasses import dataclass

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
    DATUM_BOX,
    DATUM_REACH,
    FCF_HEIGHT,
    FRAME,
    SURFACE_LONG,
    SURFACE_SHORT,
    THICK,
    THIN,
    DimText,
    Pen,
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

TEMPLATE_ID = "iso_a3_v1"
TEMPLATE_GROUP = "seen"
PAGE = (420.0, 297.0)
BORDER = (20.0, 10.0, 410.0, 287.0)  # ISO 5457: 20 mm filing margin, 10 mm elsewhere
SCALES = (("2:1", 2.0), ("1:1", 1.0), ("1:2", 0.5), ("1:5", 0.2))

TB_W = 180.0
TB_X0 = BORDER[2] - TB_W
TB_ROW = 10.0
BOM_ROW = 7.0
LABEL_CAP = 1.8
VALUE_CAP = 3.5
BOM_CAP = 2.5


# --------------------------------------------------------------------------
# Printed forms (ISO 129-1)
# --------------------------------------------------------------------------


def signed(value: str) -> str:
    """Deviation as printed: zero without sign, others with an explicit sign."""
    if value == "0" or value.startswith("-"):
        return value
    return "+" + value


def dim_text(d: Dim) -> DimText:
    prefix = f"{d.count}x " if d.count > 1 else ""
    symbol = {"diameter": DIAMETER, "radius": "R"}.get(d.kind, "")
    tol = d.tolerance
    if tol is not None and tol["type"] == "limits":
        return DimText(prefix + symbol, stacked=(tol["max"], tol["min"]), boxed=d.boxed)
    if d.kind == "thread":
        assert d.thread is not None
        main = prefix + d.thread
    elif d.kind == "chamfer":
        main = f"{prefix}{d.nominal}x{d.angle}{DEGREE}"
    else:
        main = prefix + symbol + d.nominal
    suffix, stacked = "", None
    if tol is not None:
        if tol["type"] == "symmetric":
            suffix = f" {PLUS_MINUS}{tol['value']}"
        elif tol["type"] == "fit":
            suffix = f" {tol['designation']}"
        elif tol["type"] == "deviation":
            stacked = (signed(tol["upper"]), signed(tol["lower"]))
    return DimText(main, suffix, stacked, boxed=d.boxed)


def frame_cells(f: Frame) -> list[str]:
    zone = DIAMETER if f.diameter_zone else ""
    modifier = MATERIAL_CONDITION_SYMBOL[f.material_condition] if f.material_condition else ""
    tolerance = f"{zone}{f.tolerance}" + (f" {modifier}" if modifier else "")
    return [GDT_SYMBOL[f.characteristic], tolerance, *f.datums]


# --------------------------------------------------------------------------
# Sheet furniture
# --------------------------------------------------------------------------


def _fit_cap(pen: Pen, text: str, width: float, cap: float) -> float:
    natural = pen.text_width(text, cap)
    return cap if natural <= width else cap * width / natural


def draw_frame(pen: Pen) -> None:
    x0, y0, x1, y1 = BORDER
    with pen.group("frame"):
        pen.rect(x0, y0, x1 - x0, y1 - y0, weight=FRAME)
        for x, y, dx, dy in (
            ((x0 + x1) / 2, y0, 0, -1),
            ((x0 + x1) / 2, y1, 0, 1),
            (x0, (y0 + y1) / 2, -1, 0),
            (x1, (y0 + y1) / 2, 1, 0),
        ):  # centring marks
            pen.line(x, y, x + dx * 5, y + dy * 5, weight=FRAME)


def _cell(
    pen: Pen, x: float, y: float, w: float, label: str, value: str | None, cap: float
) -> None:
    pen.rect(x, y, w, TB_ROW)
    pen.text(x + 1.2, y + TB_ROW - LABEL_CAP - 1.0, label, cap=LABEL_CAP, record=False)
    if value:
        pen.text(x + 1.5, y + 1.8, value, cap=_fit_cap(pen, value, w - 3, cap), record=False)


def _projection_symbol(pen: Pen, x: float, y: float) -> None:
    """ISO 5456-2 first-angle symbol: frustum side view left, end view right."""
    cy = y + TB_ROW / 2 - 0.6
    pen.polyline([(x, cy - 1.2), (x + 7, cy - 2.4), (x + 7, cy + 2.4), (x, cy + 1.2)], closed=True)
    pen.line(x - 1, cy, x + 8, cy, dash=DASH_CENTER)
    pen.circle(x + 13, cy, 2.4, weight=THIN)
    pen.circle(x + 13, cy, 1.2, weight=THIN)


def draw_title_block(pen: Pen, tb: dict[str, str | None]) -> float:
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
                    _projection_symbol(pen, cx + 9, y + row * TB_ROW)
                cx += w
        top = y + len(cells) * TB_ROW
        pen.rect(x, y, TB_W, top - y, weight=THICK)
        pen.box(x, y, x + TB_W, top)
    return top


BOM_COLUMNS = (
    (14.0, "ITEM", "item"),
    (48.0, "PART NUMBER", "part_number"),
    (68.0, "DESCRIPTION", "description"),
    (15.0, "QTY", "quantity"),
    (35.0, "MATERIAL", "material"),
)


def draw_bom(pen: Pen, rows: list[dict[str, object]], bottom: float) -> float:
    """Parts list above the title block, header at the bottom (ISO 7573); return top."""
    if not rows:
        return bottom
    with pen.group("bom"):
        y = bottom
        lines: list[dict[str, object] | None] = [None, *rows]
        for line in lines:
            x = TB_X0
            for w, label, key in BOM_COLUMNS:
                pen.rect(x, y, w, BOM_ROW)
                if line is None:
                    pen.text(x + 1.2, y + 2.2, label, cap=LABEL_CAP, record=False)
                elif line[key] is not None:
                    value = str(line[key])
                    cap = _fit_cap(pen, value, w - 2.4, BOM_CAP)
                    pen.text(x + 1.2, y + 2.0, value, cap=cap, record=False)
                x += w
            y += BOM_ROW
        pen.rect(TB_X0, bottom, TB_W, y - bottom, weight=THICK)
        pen.box(TB_X0, bottom, TB_X0 + TB_W, y)
    return y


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
    if corner is None:
        pen.rect(ox, oy, w, h, weight=THICK)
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
        pen.polyline(pts, weight=THICK, closed=True)
    else:
        pen.line(ox + c, oy, ox + w - c, oy, weight=THICK)
        pen.line(ox + w, oy + c, ox + w, oy + h - c, weight=THICK)
        pen.line(ox + w - c, oy + h, ox + c, oy + h, weight=THICK)
        pen.line(ox, oy + h - c, ox, oy + c, weight=THICK)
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


def draw_sheet(plate: Plate, scale: float, tb: dict[str, str | None]) -> tuple[bytes, list[str]]:
    """Render the sheet; return the PDF and the list of layout problems."""
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(PAGE[0] * mm, PAGE[1] * mm), invariant=1, pageCompression=1)
    pen = Pen(canvas)
    draw_frame(pen)
    stack_top = draw_bom(pen, plate.bom, draw_title_block(pen, tb))

    s = scale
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
    texts_b = [dim_text(d) for *_, d in bottom]
    heights_b = [sum(dim_text_size(pen, t)[1:]) + 1.0 for t in texts_b]
    offsets_b, depth = [], gap_bottom
    for k, height in enumerate(heights_b):
        depth += height + (0 if k == 0 else 4.0)
        offsets_b.append(depth)
    texts_l = [dim_text(d) for *_, d in left]
    widths_l = [vertical_dim_text_width(pen, t) for t in texts_l]
    offsets_l, reach = [], gap_left
    for width in widths_l:
        offsets_l.append(reach)
        reach += width + 4.0
    side_text = dim_text(plate.thickness)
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
            pen.arc(px, py, thread_r * s, 0, 270, weight=THIN)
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

    # Side view (first angle: view from the left, placed on the right).
    with pen.group("view-side"):
        pen.rect(sx, vy, T * s, H * s, weight=THICK)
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
                dim_text(plate.holes),
                plate.hole_frame,
            )
        )
    if plate.threads:
        x, y = to_main(*threads[1])
        notes.append(
            Note("note-threads", _on_circle(x, y, thread_r * s, 45), dim_text(plate.threads))
        )
    if plate.bore:
        x, y = to_main(W / 2, H / 2)
        notes.append(
            Note(
                "note-bore",
                _on_circle(x, y, bore_r * s, 60),
                dim_text(plate.bore),
                plate.bore_frame,
                plate.bore_finish,
            )
        )
        if plate.bore_chamfer:
            target = _on_circle(x, y, (bore_r + chamfer_c) * s, 20)
            notes.append(Note("note-bore-chamfer", target, dim_text(plate.bore_chamfer)))
    if plate.corner:
        c = float(plate.corner.value)
        if plate.corner.kind == "radius":
            target = _on_circle(*to_main(W - c, H - c), c * s, 45)
        else:
            target = to_main(W - c / 2, H - c / 2)
        notes.append(Note("note-corner", target, dim_text(plate.corner)))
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
            cursor = _draw_note(pen, note, nx, cursor)

    if plate.general_finish:
        with pen.group("general-finish"):
            general = plate.general_finish.text
            x = BORDER[2] - 4.0 - surface_symbol_width(pen, general)
            surface_symbol(
                pen, x + SURFACE_SHORT * math.tan(math.radians(30)), stack_top + 3.0, general
            )

    canvas.showPage()
    canvas.save()
    return buffer.getvalue(), collisions(pen.boxes, BORDER)


def _note_height(pen: Pen, note: Note) -> float:
    """Vertical space `_draw_note` uses, including the gap to the next note."""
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


def _draw_note(pen: Pen, note: Note, nx: float, top: float) -> float:
    """Draw one note with its top at `top`; return the top of the next note."""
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
                pen, nx + width + 4.0 + SURFACE_SHORT * t30, shoulder_y, note.finish.text
            )
        anchor = (nx - 3.0, shoulder_y)
        y = shoulder_y
    elif note.finish is not None:
        tip_y = top - SURFACE_LONG - 0.5
        pen.line(nx - 3.0, tip_y, nx + 2.0, tip_y, record=True)
        surface_symbol(pen, nx + 2.0, tip_y, note.finish.text)
        anchor = (nx - 3.0, tip_y)
        y = tip_y
    if note.frame is not None:
        fy = y - 1.0 - FCF_HEIGHT
        feature_control_frame(pen, nx, fy, frame_cells(note.frame))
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


def render(plate: Plate) -> tuple[bytes, str]:
    """Try drawing scales in order; return the first collision-free PDF and its scale."""
    problems: list[str] = []
    for label, factor in SCALES:
        tb = {**plate.title_block, "scale": label}
        pdf, problems = draw_sheet(plate, factor, tb)
        if not problems:
            return pdf, label
    raise LayoutError("; ".join(problems[:5]))


class LayoutError(RuntimeError):
    pass
