"""Controlled raster degradation of level-0 sheets (spec P1.0c).

`degrade(png, template_id, seed, level)` -> (PNG bytes, recorded parameters),
pure and deterministic. Degradation never changes content, so a variant keeps
the level-0 record.
"""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from drawing_extraction.synth.fonts import FONT_DIR

REFERENCE_DPI = 200
INK = 200  # level-0 pixels darker than this are ink
STAMP_MARGIN_MM = 2.0
STAMP_TRIES = 200
STAMP_TEXTS = ("COPY", "FOR REFERENCE ONLY", "UNCONTROLLED", "NOT FOR MANUFACTURE")
BLOCK = 8  # px; ink grid cell for stamp placement


class DegradationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Level:
    rotation: float  # max |degrees|
    dpi: int  # effective resolution
    blur: float  # Gaussian sigma, px at the reference DPI
    gradient: float  # max paper darkening of the illumination field
    contrast: float  # ink contrast; 1 keeps black ink black
    noise: float  # Gaussian sigma, gray levels
    specks: float  # dark specks per million pixels
    jpeg: int  # JPEG quality
    stamp: float  # probability of a stamp
    folds: tuple[int, int]  # fold-line count, inclusive range


LEVELS: dict[int, Level] = {
    1: Level(0.5, 200, 0.5, 0.05, 1.00, 3.0, 0.0, 90, 0.0, (0, 0)),
    2: Level(1.2, 150, 0.8, 0.12, 0.90, 6.0, 10.0, 75, 0.5, (0, 1)),
    3: Level(2.0, 110, 1.1, 0.20, 0.80, 10.0, 40.0, 55, 1.0, (1, 2)),
}

Gray = npt.NDArray[np.float64]


def rng_for(template_id: str, seed: int, level: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{template_id}:{seed}:d{level}".encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "big")))


def px(mm: float) -> float:
    return mm * REFERENCE_DPI / 25.4


def _stamp_image(rng: np.random.Generator) -> tuple[Image.Image, dict[str, Any]]:
    text = STAMP_TEXTS[int(rng.integers(len(STAMP_TEXTS)))]
    size = round(px(float(rng.uniform(5.0, 8.0))) / 0.73)  # cap height -> font size
    font = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), size)
    left, top, right, bottom = (round(v) for v in font.getbbox(text))
    pad, line = round(size * 0.35), max(2, round(size * 0.08))
    width, height = right - left + 2 * pad, bottom - top + 2 * pad
    gray = int(rng.integers(90, 151))
    image = Image.new("L", (width + 2 * line, height + 2 * line), 255)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (line, line, line + width, line + height), radius=pad, outline=gray, width=line
    )
    draw.text((line + pad - left, line + pad - top), text, font=font, fill=gray)
    angle = round(float(rng.uniform(-15.0, 15.0)), 2)
    rotated = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    return rotated, {"text": text, "angle": angle, "gray": gray}


def _place_stamp(
    image: Gray, ink: npt.NDArray[np.bool_], rng: np.random.Generator
) -> dict[str, Any] | None:
    stamp, info = _stamp_image(rng)
    sw, sh = stamp.size
    h, w = image.shape
    if sw >= w or sh >= h:
        return None
    # Coarse ink grid, dilated by the margin; a stamp box must cover no ink cell.
    gh, gw = math.ceil(h / BLOCK), math.ceil(w / BLOCK)
    padded = np.zeros((gh * BLOCK, gw * BLOCK), dtype=bool)
    padded[:h, :w] = ink
    grid = padded.reshape(gh, BLOCK, gw, BLOCK).any(axis=(1, 3))
    reach = math.ceil(px(STAMP_MARGIN_MM) / BLOCK)
    dilated = np.zeros_like(grid)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            dilated[max(dy, 0) : gh + min(dy, 0), max(dx, 0) : gw + min(dx, 0)] |= grid[
                max(-dy, 0) : gh + min(-dy, 0), max(-dx, 0) : gw + min(-dx, 0)
            ]
    integral = np.pad(dilated.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    for _ in range(STAMP_TRIES):
        x0, y0 = int(rng.integers(0, w - sw)), int(rng.integers(0, h - sh))
        g0, g1 = y0 // BLOCK, math.ceil((y0 + sh) / BLOCK)
        c0, c1 = x0 // BLOCK, math.ceil((x0 + sw) / BLOCK)
        covered = integral[g1, c1] - integral[g0, c1] - integral[g1, c0] + integral[g0, c0]
        if covered == 0:
            patch = np.asarray(stamp, dtype=np.float64)
            region = image[y0 : y0 + sh, x0 : x0 + sw]
            np.minimum(region, patch, out=region)
            return {**info, "box": [x0, y0, x0 + sw, y0 + sh]}
    return None


def _fold(image: Gray, rng: np.random.Generator, axis: int) -> dict[str, Any]:
    """A crease across the sheet: 1 px dark line, soft shadow on one side."""
    h, w = image.shape
    length = w if axis == 0 else h  # axis 0: vertical crease at an x position
    position = round(length / 2 + px(float(rng.uniform(-15.0, 15.0))))
    side = 1 if rng.random() < 0.5 else -1
    coords = np.arange(length, dtype=np.float64) - position
    shadow = np.where(side * coords > 0, 12.0 * np.exp(-np.abs(coords) / (px(3.0) / 2)), 0.0)
    profile = np.where(np.abs(coords) < 0.5, 30.0, shadow)
    image -= profile[np.newaxis, :] if axis == 0 else profile[:, np.newaxis]
    return {"orientation": "vertical" if axis == 0 else "horizontal", "position": position}


def _rotation_guard(ink: npt.NDArray[np.bool_], angle: float) -> float:
    """Smallest paper margin (px) left around the rotated level-0 ink; raises if negative."""
    h, w = ink.shape
    ys, xs = np.nonzero(ink)
    if not len(xs):
        raise DegradationError("level-0 image has no ink")
    cx, cy, theta = w / 2, h / 2, math.radians(angle)
    dx, dy = xs + 0.5 - cx, ys + 0.5 - cy
    # PIL rotates counter-clockwise on screen (y down).
    rx = cx + dx * math.cos(theta) + dy * math.sin(theta)
    ry = cy - dx * math.sin(theta) + dy * math.cos(theta)
    margin = float(min(rx.min(), ry.min(), w - rx.max(), h - ry.max()))
    if margin < 0:
        raise DegradationError(f"rotation {angle}° moves ink off the page")
    return margin


def degrade(png: bytes, template_id: str, seed: int, level: int) -> tuple[bytes, dict[str, Any]]:
    if level not in LEVELS:
        raise DegradationError(f"unknown degradation level {level}; expected {sorted(LEVELS)}")
    spec = LEVELS[level]
    rng = rng_for(template_id, seed, level)
    clean = Image.open(io.BytesIO(png)).convert("L")
    image: Gray = np.asarray(clean, dtype=np.float64).copy()
    ink = image < INK
    h, w = image.shape
    params: dict[str, Any] = {"level": level}

    # Paper: stamp, folds.
    params["stamp"] = _place_stamp(image, ink, rng) if rng.random() < spec.stamp else None
    folds = int(rng.integers(spec.folds[0], spec.folds[1] + 1))
    axes = [int(a) for a in rng.permutation(2)[:folds]]
    params["folds"] = [_fold(image, rng, axis) for axis in axes]

    # Scanner: rotation, illumination and ink fade, blur, resampling.
    angle = round(float(rng.uniform(-spec.rotation, spec.rotation)), 3)
    params["rotation_deg"] = angle
    params["rotation_margin_px"] = round(_rotation_guard(ink, angle), 1)
    sheet = Image.fromarray(np.clip(image, 0, 255).round().astype(np.uint8), mode="L")
    sheet = sheet.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    image = np.asarray(sheet, dtype=np.float64)

    direction = float(rng.uniform(0, 2 * math.pi))
    gradient = round(float(rng.uniform(0.5, 1.0)) * spec.gradient, 4)
    ys, xs = np.mgrid[0:h, 0:w]
    t = xs * math.cos(direction) + ys * math.sin(direction)
    t = (t - t.min()) / (t.max() - t.min())
    image = (255 - (255 - image) * spec.contrast) * (1 - gradient * t)
    params["illumination"] = {
        "direction_deg": round(math.degrees(direction), 2),
        "gradient": gradient,
    }
    params["contrast"] = spec.contrast

    sheet = Image.fromarray(np.clip(image, 0, 255).round().astype(np.uint8), mode="L")
    sheet = sheet.filter(ImageFilter.GaussianBlur(radius=spec.blur))
    params["blur_sigma_px"] = spec.blur
    if spec.dpi < REFERENCE_DPI:
        small = (round(w * spec.dpi / REFERENCE_DPI), round(h * spec.dpi / REFERENCE_DPI))
        sheet = sheet.resize(small, Image.Resampling.BOX).resize((w, h), Image.Resampling.BICUBIC)
    params["effective_dpi"] = spec.dpi

    # Sensor: noise and specks, then JPEG.
    image = np.asarray(sheet, dtype=np.float64) + rng.normal(0.0, spec.noise, (h, w))
    count = round(spec.specks * w * h / 1e6)
    if count:
        image[rng.integers(0, h, count), rng.integers(0, w, count)] = rng.integers(0, 80, count)
    params["noise_sigma"] = spec.noise
    params["specks"] = count
    sheet = Image.fromarray(np.clip(image, 0, 255).round().astype(np.uint8), mode="L")
    jpeg = io.BytesIO()
    sheet.save(jpeg, format="JPEG", quality=spec.jpeg)
    params["jpeg_quality"] = spec.jpeg
    out = io.BytesIO()
    Image.open(io.BytesIO(jpeg.getvalue())).convert("L").save(out, format="PNG", compress_level=6)
    return out.getvalue(), params
