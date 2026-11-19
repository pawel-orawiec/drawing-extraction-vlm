from __future__ import annotations

import pytest

from drawing_extraction.normalize import canonical_decimal, normalize_text, normalize_thread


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
