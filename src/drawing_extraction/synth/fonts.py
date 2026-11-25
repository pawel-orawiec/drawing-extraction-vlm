"""Committed fonts and the fixed glyph -> font table (ADR 0001)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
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
    "dx-liberation": "LiberationSans-Regular.ttf",  # held-out lettering
    "dx-noto-italic": "NotoSans-Italic.ttf",  # held-out lettering
    "dx-liberation-mono": "LiberationMono-Regular.ttf",  # selection lettering (spec P1.2a)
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

# Drafting symbols for the held-out lettering fonts, which have none of their own
# except plus-minus, degree and multiplication signs. Drawn from the Noto symbol fonts.
HELD_OUT_GLYPH_FONT: dict[str, str] = {
    **{c: "dx-sym" for c in "\u23e4\u23e5\u232d\u2312\u2313\u232f\u2330\u24c2\u24c1\u2300\u2197"},
    **{c: "dx-math" for c in "\u2225\u27c2\u2220\u22a5"},
    **{c: "dx-sym2" for c in "\u2316\u25ce\u25cb"},
}


@dataclass(frozen=True)
class FontSet:
    """Lettering font, its cap height / em, and the fixed glyph -> font exceptions."""

    text: str
    cap_ratio: float
    glyphs: dict[str, str] = field(default_factory=dict, hash=False)

    def font_for(self, char: str) -> str:
        return self.glyphs.get(char, self.text)


DEJAVU = FontSet(TEXT_FONT, CAP_HEIGHT_RATIO, GLYPH_FONT)
LIBERATION = FontSet("dx-liberation", 1409 / 2048, HELD_OUT_GLYPH_FONT)
NOTO_ITALIC = FontSet("dx-noto-italic", 714 / 1000, HELD_OUT_GLYPH_FONT)
# The selection template takes its drafting symbols from the same Noto fonts.
LIBERATION_MONO = FontSet("dx-liberation-mono", 1349 / 2048, HELD_OUT_GLYPH_FONT)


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


def font_for(char: str, fonts: FontSet = DEJAVU) -> str:
    return fonts.font_for(char)


def runs(text: str, fonts: FontSet = DEJAVU) -> list[tuple[str, str]]:
    """Split text into (font, text) runs; refuse glyphs the font does not have."""
    out: list[tuple[str, str]] = []
    for char in text:
        font = fonts.font_for(char)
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
