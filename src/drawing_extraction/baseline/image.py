"""Input sizing for the resolution sweep (spec P1.1)."""

from __future__ import annotations

import io

from PIL import Image

SWEEP_LONG_SIDES = (1024, 1536, 2048, 2560, 3307)


def resize_long_side(png: bytes, long_side: int) -> bytes:
    """Area-average the image so its long side is `long_side` px; never upscale.

    Returns PNG bytes (grayscale kept). Deterministic for a pinned Pillow.
    """
    if long_side < 64:
        raise ValueError(f"long side {long_side} px is too small")
    image: Image.Image = Image.open(io.BytesIO(png))
    image.load()
    width, height = image.size
    scale = long_side / max(width, height)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = image.resize(size, Image.Resampling.BOX)
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=6)
    return out.getvalue()
