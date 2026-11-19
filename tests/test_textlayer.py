"""Text-layer check on hand-written text: no generator involved (spec P1.0a)."""

from __future__ import annotations

import io
from typing import Any

import pytest
from reportlab.pdfgen.canvas import Canvas

from drawing_extraction.schema import empty_record, ground_truth_errors
from drawing_extraction.textlayer import check_text, expected_needles, text_objects, text_runs

# Every string the example record claims, one PDF text object per line, as a
# drafting tool would print it.
EXAMPLE_LINES = [
    "DEV-0001",
    "Drive shaft",
    "B",
    "C45E",
    "1:1",
    "mm",
    "ISO 2768-m",
    "1/1",
    "2026-11-19",
    "120",
    "35 ±0.1",
    "⌀20 h6",
    "⌀25",
    "+0.021",
    "0",
    "4x ⌀",
    "6.012",
    "6.000",
    "2x R0.5",
    "2x 1x45°",
    "M16x1.5",
    "↗",
    "0.02",
    "A",
    "⌖",
    "⌀0.05 Ⓜ",
    "A",
    "B",
    "A",
    "B",
    "Ra 0.8",
    "Ra 0.8",
    "Ra 3.2",
]


def text(lines: list[str]) -> str:
    return "\n".join(lines)


def replaced(old: str, new: str) -> str:
    lines = list(EXAMPLE_LINES)
    lines[lines.index(old)] = new
    return text(lines)


def test_complete_text_passes(example: dict[str, Any]) -> None:
    report = check_text(example, text(EXAMPLE_LINES))
    assert report.ok, report.errors()


@pytest.mark.parametrize("index", range(len(EXAMPLE_LINES)))
def test_every_printed_string_is_required(example: dict[str, Any], index: int) -> None:
    """Deleting any single text object must fail the check (no vacuous needles)."""
    lines = EXAMPLE_LINES[:index] + EXAMPLE_LINES[index + 1 :]
    assert not check_text(example, text(lines)).ok


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("⌀20 h6", "⌀20 H6"),  # fit case is significant
        ("⌀25", "2x ⌀25"),  # count-1 item must not be satisfied by "2x"
        ("0.02", "0.020"),  # trailing zeros are significant
        ("+0.021", "-0.021"),  # sign of a deviation
        ("M16x1.5", "M16"),  # a designation is matched whole
        ("2x R0.5", "2x ⌀0.5"),  # radius is not a diameter
        ("120", "⌀120"),  # linear is not a diameter
        ("35 ±0.1", "35 0.1"),  # symmetric tolerance needs its sign
    ],
)
def test_wrong_printed_form_fails(example: dict[str, Any], old: str, new: str) -> None:
    assert not check_text(example, replaced(old, new)).ok


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("35 ±0.1", "35 ±0,1"),  # decimal comma
        ("⌀20 h6", "Ø20 h6"),  # U+00D8 as the diameter sign
        ("2x 1x45\u00b0", "2\u00d7 1\u00d745\u00b0"),  # multiplication sign
        ("Drive shaft", "Drive   shaft"),  # whitespace is not significant
    ],
)
def test_equivalent_printed_form_passes(example: dict[str, Any], old: str, new: str) -> None:
    report = check_text(example, replaced(old, new))
    assert report.ok, report.errors()


def test_multiplicity_of_surface_finish(example: dict[str, Any]) -> None:
    lines = list(EXAMPLE_LINES)
    lines.remove("Ra 0.8")
    report = check_text(example, text(lines))
    assert any("Ra 0.8" in m and "found 1, need 2" in m for m in report.missing)


def test_limits_nominal_is_not_required(example: dict[str, Any]) -> None:
    """The basic size of a limit dimension is not printed, so it is not a needle."""
    labels = [n.label for n in expected_needles(example)]
    assert not any("/dimensions/4 diameter 6 " in label for label in labels)
    assert any("/dimensions/4 limit max 6.012" in label for label in labels)


def test_absent_gdt_must_not_be_printed(example: dict[str, Any]) -> None:
    example["gdt"] = []
    example["datums"] = []
    report = check_text(example, text(EXAMPLE_LINES))
    assert report.forbidden and not report.missing


def test_absent_surface_finish_must_not_be_printed(example: dict[str, Any]) -> None:
    example["surface_finish"] = []
    assert check_text(example, text(EXAMPLE_LINES)).forbidden


def test_absent_general_tolerance_must_not_be_printed(example: dict[str, Any]) -> None:
    example["title_block"]["general_tolerance"] = None
    assert check_text(example, text(EXAMPLE_LINES)).forbidden


def test_thread_nominal_must_match_designation(example: dict[str, Any]) -> None:
    example["dimensions"][7]["nominal"] = "12"
    report = check_text(example, text(EXAMPLE_LINES))
    assert report.inconsistent


# -- inch sheets (spec P1.0b) ------------------------------------------------


def inch_record() -> dict[str, Any]:
    """Hand-written ASME/inch record; values canonical, as the labelling guide says."""
    record = empty_record()
    record["title_block"].update(
        {
            "drawing_number": "D-4711",
            "title": "COVER PLATE",
            "revision": "B",
            "material": "AL 6061-T6",
            "scale": "1:1",
            "units": "in",
            "general_tolerance": "X.XX ±.01 X.XXX ±.005",
            "sheet": "1 OF 1",
            "date": "2026-11-19",
        }
    )

    def dim(kind: str, nominal: str, tolerance: Any = None, **extra: Any) -> dict[str, Any]:
        item = {
            "kind": kind,
            "nominal": nominal,
            "count": 1,
            "tolerance": tolerance,
            "thread_designation": None,
            "angle": None,
        }
        item.update(extra)
        return item

    record["dimensions"] = [
        dim("linear", "4.000", {"type": "symmetric", "value": "0.010"}),
        dim("linear", "2.500", {"type": "deviation", "upper": "0.000", "lower": "-0.005"}),
        dim("diameter", "0.257", count=4),
        dim("chamfer", "0.030", angle="45"),
        dim("linear", "0.375", {"type": "deviation", "upper": "0.005", "lower": "0.000"}),
    ]
    record["gdt"] = [
        {
            "characteristic": "flatness",
            "tolerance": "0.002",
            "diameter_zone": False,
            "material_condition": None,
            "datums": [],
        }
    ]
    record["surface_finish"] = [{"parameter": "Ra", "value": "63", "count": 1}]
    assert ground_truth_errors(record) == []
    return record


INCH_LINES = [
    "D-4711",
    "COVER PLATE",
    "B",
    "AL 6061-T6",
    "1:1",
    "UNLESS OTHERWISE SPECIFIED: DIMENSIONS ARE IN INCHES",
    "X.XX ±.01 X.XXX ±.005",
    "1 OF 1",
    "2026-11-19",
    "4.000 ±.010",
    "2.500",
    "+.000",
    "-.005",
    "4X ⌀.257",
    ".030 X 45°",
    ".375",
    "+.005",
    "-.000",
    "⏥",
    ".002",
    "Ra 63",
]


def inch_replaced(old: str, new: str) -> str:
    lines = list(INCH_LINES)
    lines[lines.index(old)] = new
    return text(lines)


def test_inch_text_passes() -> None:
    report = check_text(inch_record(), text(INCH_LINES))
    assert report.ok, report.errors()


@pytest.mark.parametrize("index", range(len(INCH_LINES)))
def test_every_inch_string_is_required(index: int) -> None:
    lines = INCH_LINES[:index] + INCH_LINES[index + 1 :]
    assert not check_text(inch_record(), text(lines)).ok


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("4X ⌀.257", "⌀.257"),  # count prefix required
        ("2.500", "2.50"),  # trailing zeros are significant in inch too
        # The ±.010 must sit with its dimension; the block's ±.01 does not count.
        ("4.000 ±.010", "4.000"),
        ("-.005", "-.004"),
        ("UNLESS OTHERWISE SPECIFIED: DIMENSIONS ARE IN INCHES", "DIMENSIONS ARE IN MM"),
    ],
)
def test_wrong_inch_form_fails(old: str, new: str) -> None:
    assert not check_text(inch_record(), inch_replaced(old, new)).ok


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (".375", "0.375"),  # leading zero printed
        ("4X ⌀.257", "4x Ø.257"),
        ("-.000", "0.000"),  # a zero deviation may be unsigned
        (".030 X 45°", ".030x45°"),
    ],
)
def test_equivalent_inch_form_passes(old: str, new: str) -> None:
    report = check_text(inch_record(), inch_replaced(old, new))
    assert report.ok, report.errors()


def test_absent_inch_general_tolerance_must_not_be_printed() -> None:
    record = inch_record()
    record["title_block"]["general_tolerance"] = None
    report = check_text(record, text(INCH_LINES))
    assert report.forbidden and not report.missing


# -- PDF extraction: font switches inside one printed string -----------------


def _pdf(draw: Any) -> bytes:
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(600, 200), invariant=1)
    draw(canvas)
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def test_font_switch_inside_a_string_is_joined() -> None:
    def draw(c: Canvas) -> None:
        x = 50.0
        for font, chunk in (("Helvetica", "4X "), ("Courier", "O"), ("Helvetica", ".257")):
            c.setFont(font, 12)
            c.drawString(x, 100, chunk)
            x += c.stringWidth(chunk, font, 12)
        c.setFont("Helvetica", 12)
        c.drawString(x + 12, 100, "next cell")  # one em away: a separate string
        c.drawString(50, 80, "next line")

    pdf = _pdf(draw)
    # pdfium may append a generated space to an object's text; spacing is not matched.
    assert [t.strip() for t in text_objects(pdf)] == ["4X", "O", ".257", "next cell", "next line"]
    assert [t.strip() for t in text_runs(pdf)] == ["4X O.257", "next cell", "next line"]
