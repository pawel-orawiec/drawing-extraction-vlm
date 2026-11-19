"""Text-layer check on hand-written text: no generator involved (spec P1.0a)."""

from __future__ import annotations

from typing import Any

import pytest

from drawing_extraction.textlayer import check_text, expected_needles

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
