from __future__ import annotations

import pytest

from drawing_extraction.normalize import (
    canonical_decimal,
    normalize_text,
    normalize_thread,
    text_key,
    thread_key,
)


@pytest.mark.parametrize(
    ("printed", "canonical"),
    [
        ("0.02", "0.02"),
        ("0,02", "0.02"),
        (".02", "0.02"),
        ("+0.02", "0.02"),
        ("-.5", "-0.5"),
        ("\u22120.013", "-0.013"),  # typographic minus
        ("\u20130.013", "-0.013"),  # en dash
        (" 0.1 ", "0.1"),
        ("007.5", "7.5"),
        ("0", "0"),
        ("-0", "0"),
        ("-0.00", "0.00"),
        ("120", "120"),
        # Trailing zeros are significant (decision 3).
        ("0.020", "0.020"),
        ("6.000", "6.000"),
    ],
)
def test_canonical_decimal(printed: str, canonical: str) -> None:
    assert canonical_decimal(printed) == canonical


def test_trailing_zeros_are_not_removed() -> None:
    assert canonical_decimal("0.020") != canonical_decimal("0.02")


@pytest.mark.parametrize("bad", ["", ".", "-", "1.2.3", "1e-3", "abc", "1/2", "0.02mm"])
def test_non_decimals_are_rejected(bad: str) -> None:
    assert canonical_decimal(bad) is None


def test_canonical_decimal_is_idempotent() -> None:
    for printed in ["0,020", "-.5", "+007.10", "\u22120"]:
        once = canonical_decimal(printed)
        assert once is not None
        assert canonical_decimal(once) == once


def test_text_whitespace_only() -> None:
    assert normalize_text("  Drive \n  shaft ") == "Drive shaft"
    assert normalize_text("H7") != normalize_text("h7")


def test_thread_multiplication_sign() -> None:
    assert normalize_thread("M8\u00d71.25") == "M8x1.25"


def test_text_key_ignores_whitespace_but_not_case_or_words() -> None:
    assert text_key("ISO 2768 - mK") == text_key("ISO 2768-mK")
    assert text_key("Drive  shaft") == text_key("Driveshaft")
    assert text_key("H7") != text_key("h7")
    assert text_key("ISO 2768-mK (UOS)") != text_key("ISO 2768-mK")


@pytest.mark.parametrize(
    "spelling",
    ["M12x1.75 6H", "M12 x 1.75 - 6H", "M12X1.75-6H", "M12\u00d71.75 6H", "M12 X 1.75 6H"],
)
def test_thread_key_spellings_match(spelling: str) -> None:
    assert thread_key(spelling) == thread_key("M12x1.75-6H")


def test_thread_key_keeps_meaning() -> None:
    assert thread_key("M8x1.25 6H") != thread_key("M8x1.25 6g")  # internal vs external class
    assert thread_key("M8x1.25") != thread_key("M8x1.25 6H")  # the class still counts
    assert thread_key("M8x1") != thread_key("M8x1.25")
