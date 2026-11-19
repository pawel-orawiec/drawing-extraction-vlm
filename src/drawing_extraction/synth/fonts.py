"""Committed fonts and the fixed glyph -> font table (ADR 0001)."""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FONT_DIR = Path(__file__).resolve().parent / "fonts"

# Registered reportlab font name -> committed file.
FONT_FILES: dict[str, str] = {
    "dx-text": "DejaVuSans.ttf",
    "dx-sym": "NotoSansSymbols-Regular.ttf",
    "dx-sym2": "NotoSansSymbols2-Regular.ttf",
    "dx-math": "NotoSansMath-Regular.ttf",
}
TEXT_FONT = "dx-text"

# Glyphs DejaVu Sans lacks; everything else is drawn in TEXT_FONT.
GLYPH_FONT: dict[str, str] = {
    "⏤": "dx-sym",  # ⏤ straightness
    "⌭": "dx-sym",  # ⌭ cylindricity
    "⌒": "dx-sym",  # ⌒ profile of a line
    "⌓": "dx-sym",  # ⌓ profile of a surface
    "⌯": "dx-sym",  # ⌯ symmetry
    "⌰": "dx-sym",  # ⌰ total runout
    "Ⓜ": "dx-sym",  # Ⓜ
    "Ⓛ": "dx-sym",  # Ⓛ
    "⌖": "dx-sym2",  # ⌖ position
    "⟂": "dx-math",  # ⟂ perpendicularity
}

# DejaVu Sans cap height / em (1493 / 2048): font size for a given cap height.
CAP_HEIGHT_RATIO = 1493 / 2048


class MissingGlyphError(ValueError):
    pass


@cache
def register_fonts() -> dict[str, TTFont]:
    fonts = {name: TTFont(name, str(FONT_DIR / filename)) for name, filename in FONT_FILES.items()}
    for font in fonts.values():
        pdfmetrics.registerFont(font)
    return fonts


@cache
def _cmap(font_name: str) -> frozenset[int]:
    return frozenset(register_fonts()[font_name].face.charToGlyph)


def font_for(char: str) -> str:
    return GLYPH_FONT.get(char, TEXT_FONT)


def runs(text: str) -> list[tuple[str, str]]:
    """Split text into (font, text) runs; refuse glyphs the font does not have."""
    out: list[tuple[str, str]] = []
    for char in text:
        font = font_for(char)
        if char != " " and ord(char) not in _cmap(font):
            raise MissingGlyphError(f"{char!r} (U+{ord(char):04X}) is not in {font}")
        if out and out[-1][0] == font:
            out[-1] = (font, out[-1][1] + char)
        else:
            out.append((font, char))
    return out


def font_hashes() -> dict[str, str]:
    return {
        filename: hashlib.sha256((FONT_DIR / filename).read_bytes()).hexdigest()
        for filename in FONT_FILES.values()
    }
