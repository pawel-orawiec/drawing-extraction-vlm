"""Deterministic sheet generation (spec P1.0a).

`(GENERATOR_VERSION, template_id, seed)` -> identical record, PDF bytes and PNG
bytes on the pinned environment.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
import PIL
import PIL.features
import pypdfium2 as pdfium
import pypdfium2.version as pdfium_version
import reportlab

from drawing_extraction import SCHEMA_VERSION
from drawing_extraction.schema import Record, ground_truth_errors
from drawing_extraction.synth import GENERATOR_VERSION
from drawing_extraction.synth.degrade import DegradationError, degrade
from drawing_extraction.synth.fonts import font_hashes
from drawing_extraction.synth.plate import density, hard_cases, plate_record, sample_plate, tier
from drawing_extraction.synth.templates import (
    asme_b_h1,
    iso_a3_h1,
    iso_a3_s1,
    iso_a3_t1,
    iso_a3_v1,
)

REFERENCE_DPI = 200
MAX_ATTEMPTS = 20
TEMPLATES: dict[str, ModuleType] = {
    t.TEMPLATE_ID: t for t in (iso_a3_v1, iso_a3_h1, asme_b_h1, iso_a3_s1, iso_a3_t1)
}

# Seed ranges per split, [low, high); high None = unbounded.
SPLIT_SEEDS: dict[str, tuple[int, int | None]] = {
    "dev": (100_000, 200_000),
    "test": (200_000, 1_000_000),
    "train": (1_000_000, None),
}


class GenerationError(RuntimeError):
    pass


@dataclass(frozen=True)
class GeneratedSheet:
    sheet_id: str
    record: Record
    pdf: bytes
    png: bytes
    meta: dict[str, Any]


def sheet_id(template_id: str, seed: int) -> str:
    return f"{template_id}-{seed:07d}"


def check_seed(split: str, seed: int) -> None:
    if split not in SPLIT_SEEDS:
        raise GenerationError(f"unknown split {split!r}; expected one of {sorted(SPLIT_SEEDS)}")
    low, high = SPLIT_SEEDS[split]
    if seed < low or (high is not None and seed >= high):
        raise GenerationError(f"seed {seed} is outside the {split} range [{low}, {high})")


def check_template(split: str, template_id: str) -> None:
    """Held-out templates produce `test` sheets only (spec P1.0b); selection
    templates produce `dev` sheets only (spec P1.2a); train-only templates
    produce `train` sheets only (spec P1.2r)."""
    template = TEMPLATES.get(template_id)
    if template is None:
        raise GenerationError(
            f"unknown template {template_id!r}; expected one of {sorted(TEMPLATES)}"
        )
    if template.TEMPLATE_GROUP == "held_out" and split != "test":
        raise GenerationError(f"template {template_id} is held out: test split only, not {split}")
    if template.TEMPLATE_GROUP == "train_only" and split != "train":
        raise GenerationError(f"template {template_id} is train only, not {split}")
    if template.TEMPLATE_GROUP == "selection" and split != "dev":
        raise GenerationError(
            f"template {template_id} is a selection template: dev split only, not {split}"
        )


def rng_for(template_id: str, seed: int, attempt: int) -> random.Random:
    digest = hashlib.sha256(f"{template_id}:{seed}:{attempt}".encode()).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def rasterize(pdf: bytes, dpi: int = REFERENCE_DPI) -> bytes:
    document = pdfium.PdfDocument(pdf)
    try:
        bitmap = document[0].render(scale=dpi / 72, grayscale=True)
        image = bitmap.to_pil()
    finally:
        document.close()
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=6)
    return out.getvalue()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_bytes(record: Record) -> bytes:
    return (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode()


def library_versions() -> dict[str, str]:
    return {
        "reportlab": str(reportlab.Version),
        "pypdfium2": str(pdfium_version.PYPDFIUM_INFO),
        "pdfium": str(pdfium_version.PDFIUM_INFO),
        "pillow": str(PIL.__version__),
        "libjpeg": str(PIL.features.version("jpg")),
        "numpy": str(numpy.__version__),
    }


def generate_sheet(template_id: str, seed: int, *, png: bool = True) -> GeneratedSheet:
    template = TEMPLATES.get(template_id)
    if template is None:
        raise GenerationError(f"unknown template {template_id!r}")
    failures = []
    for attempt in range(MAX_ATTEMPTS):
        plate = sample_plate(rng_for(template_id, seed, attempt), template.VOCABULARY)
        restyle = getattr(template, "restyle", None)
        if restyle is not None:  # train-only conventions (spec P1.2r); own random stream
            plate = restyle(plate, rng_for(f"{template_id}:restyle", seed, attempt))
        try:
            pdf, scale = template.render(plate)
        except template.LayoutError as exc:
            failures.append(str(exc))
            continue
        plate.title_block["scale"] = scale
        record = plate_record(plate)
        errors = ground_truth_errors(record)
        if errors:  # a generator bug, never a layout matter
            raise GenerationError(f"seed {seed}: invalid record: {errors}")
        image = rasterize(pdf) if png else b""
        cases = hard_cases(record, plate.absent)
        meta = {
            "sheet_id": sheet_id(template_id, seed),
            "source": "synthetic",
            "template": template_id,
            "template_group": template.TEMPLATE_GROUP,
            "seed": seed,
            "attempt": attempt,
            "generator_version": GENERATOR_VERSION,
            "schema_version": SCHEMA_VERSION,
            "scale": scale,
            "dpi": REFERENCE_DPI,
            "degradation": {"level": 0},
            "density": density(record),
            "hard_cases": cases,
            "tier": tier(cases),
            "absent_fields": plate.absent,
            "sha256": {
                "record": sha256(record_bytes(record)),
                "pdf": sha256(pdf),
                "png": sha256(image) if png else None,
            },
            "fonts": font_hashes(),
            "libraries": library_versions(),
        }
        return GeneratedSheet(meta["sheet_id"], record, pdf, image, meta)
    raise GenerationError(
        f"seed {seed}: no layout after {MAX_ATTEMPTS} attempts; last: {failures[-1][:300]}"
    )


def degrade_sheet(sheet: GeneratedSheet, level: int) -> GeneratedSheet:
    """A degraded variant: same record and PDF, degraded PNG (spec P1.0c)."""
    if level == 0:
        return sheet
    if not sheet.png:
        raise GenerationError("degradation needs the level-0 PNG")
    meta = sheet.meta
    try:
        png, params = degrade(sheet.png, meta["template"], meta["seed"], level)
    except DegradationError as exc:
        raise GenerationError(f"{sheet.sheet_id}: {exc}") from exc
    variant_id = f"{sheet.sheet_id}-d{level}"
    variant_meta = {
        **meta,
        "sheet_id": variant_id,
        "level0_sheet_id": sheet.sheet_id,
        "degradation": params,
        "sha256": {**meta["sha256"], "png": sha256(png), "level0_png": meta["sha256"]["png"]},
    }
    return GeneratedSheet(variant_id, sheet.record, sheet.pdf, png, variant_meta)


def manifest_row(sheet: GeneratedSheet, split: str) -> dict[str, Any]:
    meta = sheet.meta
    return {
        "sheet_id": sheet.sheet_id,
        "split": split,
        "source": meta["source"],
        "template_group": meta["template_group"],
        "template": meta["template"],
        "degradation_level": meta["degradation"]["level"],
        "tier": meta["tier"],
    }


def write_sheet(root: Path, sheet: GeneratedSheet) -> None:
    (root / "records").mkdir(parents=True, exist_ok=True)
    (root / "records" / f"{sheet.sheet_id}.json").write_bytes(record_bytes(sheet.record))
    folder = root / "sheets" / sheet.sheet_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sheet.pdf").write_bytes(sheet.pdf)
    if sheet.png:
        (folder / "sheet.png").write_bytes(sheet.png)
    (folder / "meta.json").write_text(json.dumps(sheet.meta, indent=2, ensure_ascii=False) + "\n")
