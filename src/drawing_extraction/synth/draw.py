"""Drafting primitives on a reportlab canvas, in sheet millimetres.

`Pen` records the bounding box of everything that carries text or a symbol,
tagged with an annotation group, so a template can reject layouts in which two
annotations overlap (spec P1.0a, "Layout failure behaviour").
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas

from drawing_extraction.synth.fonts import DEJAVU, FontSet, register_fonts, runs

SMALL = 0.7  # stacked deviations relative to the cap height
DASH_HIDDEN = (3.0, 1.5)
DASH_CENTER = (12.0, 1.5, 1.5, 1.5)
ARROW_LEN = 3.0
ARROW_HALF_WIDTH = 0.6
DATUM_STEM = 3.0
DATUM_TRIANGLE = 3.0


@dataclass(frozen=True)
class Style:
    """Line widths (mm), lettering font and cap height (mm) of one template.

    The defaults are the seen template's ISO 128 line group 0.5 and 3.5 mm
    ISO 3098 lettering in DejaVu Sans.
    """

    fonts: FontSet = DEJAVU
    thick: float = 0.5
    thin: float = 0.25
    frame: float = 0.7
    cap: float = 3.5

    @property
    def fcf_height(self) -> float:
        return 2 * self.cap

    @property
    def datum_box(self) -> float:
        return 2 * self.cap

    @property
    def datum_reach(self) -> float:
        return DATUM_TRIANGLE * 0.87 + DATUM_STEM + self.datum_box

    @property
    def surface_short(self) -> float:
        return 1.4 * self.cap

    @property
    def surface_long(self) -> float:
        return 2.8 * self.cap

    def font_size(self, cap_height: float) -> float:
        return cap_height / self.fonts.cap_ratio


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    group: str
    kind: str = "ink"  # "ink" (text, symbols) or "line" (strokes that text must not touch)

    def overlaps(self, other: Box, margin: float = 0.0) -> bool:
        return (
            self.x0 < other.x1 + margin
            and other.x0 < self.x1 + margin
            and self.y0 < other.y1 + margin
            and other.y0 < self.y1 + margin
        )

    def inside(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        return self.x0 >= x0 and self.y0 >= y0 and self.x1 <= x1 and self.y1 <= y1


class Pen:
    def __init__(self, canvas: Canvas, style: Style | None = None) -> None:
        register_fonts()
        self.style = style or Style()
        self.c = canvas
        self.c.scale(mm, mm)
        self.c.setLineCap(0)
        self.c.setLineJoin(0)
        self.boxes: list[Box] = []
        self._group = "sheet"

    @contextmanager
    def group(self, name: str) -> Iterator[None]:
        previous, self._group = self._group, name
        try:
            yield
        finally:
            self._group = previous

    def box(self, x0: float, y0: float, x1: float, y1: float) -> Box:
        b = Box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), self._group)
        self.boxes.append(b)
        return b

    # -- strokes -----------------------------------------------------------

    def _stroke(self, weight: float | None, dash: Sequence[float] | None) -> None:
        self.c.setLineWidth(self.style.thin if weight is None else weight)
        if dash:
            self.c.setDash(list(dash), 0)
        else:
            self.c.setDash([], 0)

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        weight: float | None = None,
        dash: Sequence[float] | None = None,
        record: bool = False,
    ) -> None:
        self._stroke(weight, dash)
        self.c.line(x1, y1, x2, y2)
        if record:
            self.record_segment(x1, y1, x2, y2)

    def record_segment(self, x1: float, y1: float, x2: float, y2: float) -> None:
        """Record a stroke as thin boxes (several for a diagonal) for collision checks."""
        length = math.hypot(x2 - x1, y2 - y1)
        pieces = 1 if x1 == x2 or y1 == y2 else max(1, math.ceil(length / 2.0))
        for k in range(pieces):
            ax, ay = x1 + (x2 - x1) * k / pieces, y1 + (y2 - y1) * k / pieces
            bx, by = x1 + (x2 - x1) * (k + 1) / pieces, y1 + (y2 - y1) * (k + 1) / pieces
            self.boxes.append(
                Box(
                    min(ax, bx) - 0.1,
                    min(ay, by) - 0.1,
                    max(ax, bx) + 0.1,
                    max(ay, by) + 0.1,
                    self._group,
                    "line",
                )
            )

    def polyline(
        self,
        points: Sequence[tuple[float, float]],
        weight: float | None = None,
        closed: bool = False,
        fill: bool = False,
    ) -> None:
        self._stroke(weight, None)
        path = self.c.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        if closed:
            path.close()
        self.c.drawPath(path, stroke=1, fill=1 if fill else 0)

    def rect(self, x: float, y: float, w: float, h: float, weight: float | None = None) -> None:
        self._stroke(weight, None)
        self.c.rect(x, y, w, h, stroke=1, fill=0)

    def circle(
        self,
        x: float,
        y: float,
        r: float,
        weight: float | None = None,
        dash: Sequence[float] | None = None,
    ) -> None:
        self._stroke(self.style.thick if weight is None else weight, dash)
        self.c.circle(x, y, r, stroke=1, fill=0)

    def arc(
        self, x: float, y: float, r: float, start: int, extent: int, weight: float | None = None
    ) -> None:
        """Arc of a circle centred at (x, y); angles in degrees, counter-clockwise."""
        self._stroke(self.style.thick if weight is None else weight, None)
        path = self.c.beginPath()
        path.arc(x - r, y - r, x + r, y + r, startAng=start, extent=extent)
        self.c.drawPath(path, stroke=1, fill=0)

    def arrow(self, x: float, y: float, dx: float, dy: float) -> None:
        """Filled arrowhead with its tip at (x, y), pointing along (dx, dy)."""
        n = math.hypot(dx, dy)
        ux, uy = dx / n, dy / n
        bx, by = x - ux * ARROW_LEN, y - uy * ARROW_LEN
        px, py = -uy * ARROW_HALF_WIDTH, ux * ARROW_HALF_WIDTH
        self._stroke(None, None)
        path = self.c.beginPath()
        path.moveTo(x, y)
        path.lineTo(bx + px, by + py)
        path.lineTo(bx - px, by - py)
        path.close()
        self.c.drawPath(path, stroke=0, fill=1)

    # -- text --------------------------------------------------------------

    def text_width(self, text: str, cap: float | None = None) -> float:
        size = self.style.font_size(self.style.cap if cap is None else cap)
        return sum(pdfmetrics.stringWidth(t, f, size) for f, t in runs(text, self.style.fonts))

    def text(
        self,
        x: float,
        y: float,
        text: str,
        cap: float | None = None,
        anchor: str = "start",
        record: bool = True,
    ) -> Box:
        """Draw `text` with its baseline at y; anchor is start, middle or end."""
        cap = self.style.cap if cap is None else cap
        size = self.style.font_size(cap)
        width = self.text_width(text, cap)
        x0 = {"start": x, "middle": x - width / 2, "end": x - width}[anchor]
        cursor = x0
        for font, chunk in runs(text, self.style.fonts):
            self.c.setFont(font, size)
            self.c.drawString(cursor, y, chunk)
            cursor += pdfmetrics.stringWidth(chunk, font, size)
        b = Box(x0, y - 0.25 * size, x0 + width, y + cap + 0.2, self._group)
        if record:
            self.boxes.append(b)
        return b


# --------------------------------------------------------------------------
# Dimension text
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DimText:
    """A printed dimension: `main`, then `suffix` inline, then a stacked pair."""

    main: str
    suffix: str = ""
    stacked: tuple[str, str] | None = None
    boxed: bool = False  # theoretically exact dimension (ISO 1101)


STACK_GAP = 0.6


def dim_text_size(pen: Pen, t: DimText) -> tuple[float, float, float]:
    """(width, height above baseline, depth below baseline)."""
    H, font_size = pen.style.cap, pen.style.font_size
    width = pen.text_width(t.main + t.suffix)
    above, below = H + 0.2, 0.25 * font_size(H)
    if t.stacked:
        small = SMALL * H
        width += STACK_GAP + max(pen.text_width(s, small) for s in t.stacked)
        above = max(above, 0.55 * H + small + 0.2)
        below = max(below, 0.45 * H + 0.25 * font_size(small))
    if t.boxed:
        width += 2.0
        above += 1.0
        below += 1.0
    return width, above, below


def draw_dim_text(pen: Pen, x: float, y: float, t: DimText) -> Box:
    """Draw with the main baseline at y and the left edge at x."""
    width, above, below = dim_text_size(pen, t)
    left = x + (1.0 if t.boxed else 0.0)
    b = pen.text(left, y, t.main + t.suffix, record=False)
    H = pen.style.cap
    if t.stacked:
        small = SMALL * H
        sx = b.x1 + STACK_GAP
        pen.text(sx, y + 0.55 * H, t.stacked[0], cap=small, record=False)
        pen.text(sx, y - 0.45 * H, t.stacked[1], cap=small, record=False)
    if t.boxed:
        pen.rect(x, y - below, width, above + below)
    return pen.box(x, y - below, x + width, y + above)


def horizontal_dim(
    pen: Pen,
    x1: float,
    x2: float,
    y_feature1: float,
    y_feature2: float,
    y_dim: float,
    t: DimText,
) -> None:
    """Horizontal dimension; extension lines run from each feature to y_dim."""
    for x, yf in ((x1, y_feature1), (x2, y_feature2)):
        sign = 1 if y_dim > yf else -1
        pen.line(x, yf + sign * 1.0, x, y_dim + sign * 2.0, record=True)
    width, _above, below = dim_text_size(pen, t)
    span = x2 - x1
    if span >= width + 2 * ARROW_LEN + 2:
        pen.line(x1, y_dim, x2, y_dim, record=True)
        pen.arrow(x1, y_dim, -1, 0)
        pen.arrow(x2, y_dim, 1, 0)
        tx = (x1 + x2) / 2 - width / 2
    else:  # arrows outside, text beyond the right arrow
        pen.line(x1 - ARROW_LEN - 2, y_dim, x2 + ARROW_LEN + 2 + width + 1, y_dim, record=True)
        pen.arrow(x1, y_dim, 1, 0)
        pen.arrow(x2, y_dim, -1, 0)
        tx = x2 + ARROW_LEN + 2
    draw_dim_text(pen, tx, y_dim + 1.0 + below, t)


def vertical_dim(
    pen: Pen,
    y1: float,
    y2: float,
    x_feature1: float,
    x_feature2: float,
    x_dim: float,
    t: DimText,
) -> None:
    """Vertical dimension left of the features; text horizontal (unidirectional)."""
    for y, xf in ((y1, x_feature1), (y2, x_feature2)):
        sign = 1 if x_dim > xf else -1
        pen.line(xf + sign * 1.0, y, x_dim + sign * 2.0, y, record=True)
    width, above, below = dim_text_size(pen, t)
    pen.line(x_dim, y1, x_dim, y2, record=True)
    pen.arrow(x_dim, y1, 0, -1 if y1 < y2 else 1)
    pen.arrow(x_dim, y2, 0, 1 if y1 < y2 else -1)
    baseline = (y1 + y2) / 2 - (above - below) / 2
    draw_dim_text(pen, x_dim - 1.5 - width, baseline, t)


def vertical_dim_text_width(pen: Pen, t: DimText) -> float:
    return dim_text_size(pen, t)[0] + 1.5


# --------------------------------------------------------------------------
# Symbols
# --------------------------------------------------------------------------


def fcf_width(pen: Pen, cells: Sequence[str]) -> float:
    H, FCF_HEIGHT = pen.style.cap, pen.style.fcf_height
    return sum(max(FCF_HEIGHT, pen.text_width(cell) + H) for cell in cells)


def feature_control_frame(pen: Pen, x: float, y: float, cells: Sequence[str]) -> Box:
    """ISO 1101 tolerance frame with its lower-left corner at (x, y)."""
    H, FCF_HEIGHT = pen.style.cap, pen.style.fcf_height
    cx = x
    for cell in cells:
        w = max(FCF_HEIGHT, pen.text_width(cell) + H)
        pen.rect(cx, y, w, FCF_HEIGHT)
        pen.text(cx + w / 2, y + (FCF_HEIGHT - H) / 2, cell, anchor="middle", record=False)
        cx += w
    return pen.box(x, y, cx, y + FCF_HEIGHT)


def datum_symbol(pen: Pen, x: float, y: float, dx: float, dy: float, letter: str) -> Box:
    """Datum feature symbol on an edge at (x, y), pointing outwards along (dx, dy)."""
    H, DATUM_BOX = pen.style.cap, pen.style.datum_box
    px, py = -dy, dx
    half = DATUM_TRIANGLE / 2
    height = DATUM_TRIANGLE * 0.87
    apex = (x + dx * height, y + dy * height)
    pen.polyline(
        [(x + px * half, y + py * half), (x - px * half, y - py * half), apex],
        closed=True,
        fill=True,
    )
    end = (apex[0] + dx * DATUM_STEM, apex[1] + dy * DATUM_STEM)
    pen.line(apex[0], apex[1], end[0], end[1])
    # Box centre, DATUM_BOX/2 beyond the stem end.
    cx, cy = end[0] + dx * DATUM_BOX / 2, end[1] + dy * DATUM_BOX / 2
    pen.rect(cx - DATUM_BOX / 2, cy - DATUM_BOX / 2, DATUM_BOX, DATUM_BOX)
    pen.text(cx, cy - H / 2, letter, anchor="middle", record=False)
    # The triangle sits on the feature's edge by design; the box starts just off it.
    ox, oy = x + dx * 0.4, y + dy * 0.4
    return pen.box(
        min(ox - px * half, cx - DATUM_BOX / 2),
        min(oy - py * half, cy - DATUM_BOX / 2),
        max(ox + px * half, cx + DATUM_BOX / 2),
        max(oy + py * half, cy + DATUM_BOX / 2),
    )


def surface_symbol_width(pen: Pen, requirement: str) -> float:
    SURFACE_LONG = pen.style.surface_long
    return SURFACE_LONG * math.tan(math.radians(30)) + 1.0 + pen.text_width(requirement) + 1.0


def surface_symbol(pen: Pen, x: float, y: float, requirement: str) -> Box:
    """ISO 21920-1 symbol, material removal required, tip at (x, y) touching below."""
    H, SURFACE_SHORT, SURFACE_LONG = pen.style.cap, pen.style.surface_short, pen.style.surface_long
    t30 = math.tan(math.radians(30))
    left = (x - SURFACE_SHORT * t30, y + SURFACE_SHORT)
    top = (x + SURFACE_LONG * t30, y + SURFACE_LONG)
    pen.polyline([left, (x, y), top])
    pen.line(left[0], left[1], x + SURFACE_SHORT * t30, y + SURFACE_SHORT)  # removal bar
    text_x = top[0] + 1.0
    width = pen.text_width(requirement)
    pen.line(top[0], top[1], text_x + width + 1.0, top[1])
    pen.text(text_x, top[1] - H - 1.0, requirement, record=False)
    return pen.box(left[0], y, text_x + width + 1.0, top[1])


def collisions(boxes: Sequence[Box], frame: tuple[float, float, float, float]) -> list[str]:
    """Layout defects: anything outside the frame, or two groups' ink/lines overlapping.

    Line-on-line crossings are allowed (extension lines cross outlines in every
    drawing); ink must not touch another group's ink or lines.
    """
    problems = [f"{b.group} outside frame" for b in boxes if not b.inside(*frame)]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            if a.group == b.group or (a.kind == "line" and b.kind == "line"):
                continue
            if a.overlaps(b):
                problems.append(f"{a.group}/{a.kind} overlaps {b.group}/{b.kind}")
    return problems
