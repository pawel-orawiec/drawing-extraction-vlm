"""Exact normalization rules (spec P1.0, "Normalization").

These rules only remove spelling differences that carry no engineering meaning.
There is deliberately no fuzzy matching: anything not listed here must match
character for character.

Decimals
    - U+2212 minus, en dash and em dash -> "-"; decimal comma -> point;
    - surrounding and inner whitespace removed; leading "+" removed;
    - missing leading zero added (".02" -> "0.02", "-.5" -> "-0.5");
    - redundant leading zeros removed ("007.5" -> "7.5");
    - negative zero -> zero ("-0.00" -> "0.00");
    - trailing zeros are significant and kept ("0.020" != "0.02", decision 3).

Text
    - Unicode NFC; any run of whitespace -> one space; stripped.
    - Case is significant (fit classes H7 vs h7 differ; part numbers are exact).
    - In thread designations the multiplication sign (U+00D7) is spelled "x".

Comparison (evaluator 1.2.0, owner decision 2026-12-04)
    - Whitespace never counts when two texts are compared ("M8 x 1.25" ==
      "M8x1.25"); case and every other character still count, so "(UOS)" or
      "h7" vs "H7" still differ.
    - Thread designations also treat "x", "X" and U+00D7 as one sign, and a
      dash before the tolerance class is optional ("M12x1.75-6H" ==
      "M12 x 1.75 6H").
    Records keep their canonical spelling; only the comparison keys change.
"""

from __future__ import annotations

import re
import unicodedata

_MINUS_SIGNS = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-"})
_DECIMAL_RE = re.compile(r"^(?P<sign>[+-]?)(?P<int>[0-9]*)(?:\.(?P<frac>[0-9]+))?$")
_WHITESPACE_RE = re.compile(r"\s+")


def canonical_decimal(value: str) -> str | None:
    """Canonical spelling of a printed decimal, or None if it is not a decimal."""
    text = _WHITESPACE_RE.sub("", value.translate(_MINUS_SIGNS)).replace(",", ".")
    match = _DECIMAL_RE.match(text)
    if match is None:
        return None
    integer, frac = match["int"], match["frac"]
    if not integer and frac is None:
        return None
    integer = integer.lstrip("0") or "0"
    body = integer if frac is None else f"{integer}.{frac}"
    is_zero = integer == "0" and (frac is None or set(frac) == {"0"})
    sign = "-" if match["sign"] == "-" and not is_zero else ""
    return sign + body


def normalize_text(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", value)).strip()


def normalize_thread(value: str) -> str:
    return normalize_text(value).replace("\u00d7", "x")


_THREAD_CLASS_DASH_RE = re.compile(r"-(?=[0-9][A-Za-z])")


def text_key(value: str) -> str:
    """Comparison form of a text value: NFC with all whitespace removed."""
    return _WHITESPACE_RE.sub("", unicodedata.normalize("NFC", value))


def thread_key(value: str) -> str:
    """Comparison form of a thread designation: `text_key`, one multiplication
    sign (`x`), and no dash before the tolerance class."""
    key = text_key(value).replace("\u00d7", "x").replace("X", "x")
    return _THREAD_CLASS_DASH_RE.sub("", key)
