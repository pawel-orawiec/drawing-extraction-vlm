"""Drafting symbols fixed by ISO standards (not by this project).

Shared by the generator (to print) and the text-layer check (to look for), since
both must follow the standard; the check's independence comes from reading the
PDF with a different library, not from a second copy of this table.
"""

from __future__ import annotations

# ISO 1101 geometric characteristic symbols, keyed by schema characteristic name.
GDT_SYMBOL: dict[str, str] = {
    "straightness": "⏤",  # ⏤
    "flatness": "⏥",  # ⏥
    "circularity": "○",  # ○
    "cylindricity": "⌭",  # ⌭
    "profile_of_a_line": "⌒",  # ⌒
    "profile_of_a_surface": "⌓",  # ⌓
    "parallelism": "∥",  # ∥
    "perpendicularity": "⟂",  # ⟂
    "angularity": "∠",  # ∠
    "position": "⌖",  # ⌖
    "concentricity": "◎",  # ◎
    "coaxiality": "◎",  # ◎
    "symmetry": "⌯",  # ⌯
    "circular_runout": "↗",  # ↗
    "total_runout": "⌰",  # ⌰
}

# ISO 1101 material condition modifiers.
MATERIAL_CONDITION_SYMBOL: dict[str, str] = {"M": "Ⓜ", "L": "Ⓛ"}  # Ⓜ Ⓛ

DIAMETER = "⌀"  # ⌀ (ISO 129); U+00D8 Ø is a common substitute in CAD output
DIAMETER_VARIANTS = (DIAMETER, "Ø")
PLUS_MINUS = "±"
DEGREE = "°"
