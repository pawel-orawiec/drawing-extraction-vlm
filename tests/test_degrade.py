"""Controlled degradation: determinism, ranges, stamps, guard, CLI (spec P1.0c)."""

from __future__ import annotations

import functools
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from drawing_extraction.cli import evaluate_main, generate_main, reference_main, textlayer_main
from drawing_extraction.evaluate import load_benchmark
from drawing_extraction.synth.degrade import LEVELS, DegradationError, degrade, px
from drawing_extraction.synth.generate import GeneratedSheet, degrade_sheet, generate_sheet
from drawing_extraction.textlayer import check_pdf

CASES = [("iso_a3_v1", 100_000), ("iso_a3_h1", 200_013), ("asme_b_h1", 200_001)]


@functools.cache
def level0(template_id: str, seed: int) -> GeneratedSheet:
    return generate_sheet(template_id, seed)


@functools.cache
def variant(template_id: str, seed: int, level: int) -> GeneratedSheet:
    return degrade_sheet(level0(template_id, seed), level)


def gray(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)), dtype=np.float64)


@pytest.mark.parametrize(("template_id", "seed"), CASES)
@pytest.mark.parametrize("level", sorted(LEVELS))
def test_variant_keeps_content_and_size(template_id: str, seed: int, level: int) -> None:
    clean, sheet = level0(template_id, seed), variant(template_id, seed, level)
    assert sheet.sheet_id == f"{clean.sheet_id}-d{level}"
    assert sheet.record == clean.record and sheet.pdf == clean.pdf
    assert sheet.meta["level0_sheet_id"] == clean.sheet_id
    image, reference = Image.open(io.BytesIO(sheet.png)), Image.open(io.BytesIO(clean.png))
    assert image.mode == "L" and image.size == reference.size
    assert sheet.png != clean.png


@pytest.mark.parametrize(("template_id", "seed"), CASES)
@pytest.mark.parametrize("level", sorted(LEVELS))
def test_recorded_parameters_lie_in_the_level_ranges(
    template_id: str, seed: int, level: int
) -> None:
    spec, d = LEVELS[level], variant(template_id, seed, level).meta["degradation"]
    assert d["level"] == level
    assert abs(d["rotation_deg"]) <= spec.rotation
    assert d["rotation_margin_px"] >= 0
    assert 0 <= d["illumination"]["gradient"] <= spec.gradient
    assert d["effective_dpi"] == spec.dpi and d["jpeg_quality"] == spec.jpeg
    assert spec.folds[0] <= len(d["folds"]) <= spec.folds[1]
    if spec.stamp == 0:
        assert d["stamp"] is None


def test_degradation_is_byte_identical() -> None:
    clean = level0("iso_a3_v1", 100_000)
    first = degrade(clean.png, "iso_a3_v1", 100_000, 3)
    assert first == degrade(clean.png, "iso_a3_v1", 100_000, 3)
    assert first[0] != degrade(clean.png, "iso_a3_v1", 100_001, 3)[0]


def test_stamps_never_cover_level0_ink() -> None:
    """Independent of the placement code: look at the clean image under each stamp box."""
    margin = int(np.ceil(px(2.0)))
    stamped = 0
    for seed in range(100_000, 100_010):
        clean = level0("iso_a3_v1", seed)
        stamp = degrade_sheet(clean, 3).meta["degradation"]["stamp"]
        if stamp is None:
            continue
        stamped += 1
        x0, y0, x1, y1 = stamp["box"]
        region = gray(clean.png)[
            max(0, y0 - margin) : y1 + margin, max(0, x0 - margin) : x1 + margin
        ]
        assert region.min() >= 200, (seed, stamp)
    assert stamped >= 7  # L3 always tries a stamp; placement rarely fails


def test_difference_from_level0_grows_with_level() -> None:
    means = []
    for level in sorted(LEVELS):
        diffs = []
        for seed in range(100_000, 100_005):
            clean = level0("iso_a3_v1", seed)
            diffs.append(np.abs(gray(degrade_sheet(clean, level).png) - gray(clean.png)).mean())
        means.append(float(np.mean(diffs)))
    assert means == sorted(means), means


def test_rotation_guard_refuses_ink_at_the_edge() -> None:
    image = Image.new("L", (800, 600), 255)
    ImageDraw.Draw(image).rectangle((0, 0, 799, 599), outline=0, width=3)
    out = io.BytesIO()
    image.save(out, format="PNG")
    with pytest.raises(DegradationError, match="off the page"):
        degrade(out.getvalue(), "edge", 1, 3)


def test_unknown_level_is_refused() -> None:
    with pytest.raises(DegradationError):
        degrade(level0("iso_a3_v1", 100_000).png, "iso_a3_v1", 100_000, 4)


def test_cli_writes_one_row_per_level(tmp_path: Path) -> None:
    root = tmp_path / "bench"
    argv = ["--output", str(root), "--split", "dev", "--seeds", "100000:100002", "--levels", "0,3"]
    assert generate_main(argv) == 0
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    assert [(r["sheet_id"], r["degradation_level"]) for r in rows] == [
        ("iso_a3_v1-0100000", 0),
        ("iso_a3_v1-0100000-d3", 3),
        ("iso_a3_v1-0100001", 0),
        ("iso_a3_v1-0100001-d3", 3),
    ]
    for row in rows:
        folder = root / "sheets" / row["sheet_id"]
        record = json.loads((root / "records" / f"{row['sheet_id']}.json").read_text())
        assert check_pdf(record, (folder / "sheet.pdf").read_bytes()).ok
        meta = json.loads((folder / "meta.json").read_text())
        assert meta["degradation"]["level"] == row["degradation_level"]
    assert (root / "records" / "iso_a3_v1-0100000.json").read_bytes() == (
        root / "records" / "iso_a3_v1-0100000-d3.json"
    ).read_bytes()
    assert len(load_benchmark(root).sheets) == 4
    assert textlayer_main(["--benchmark", str(root)]) == 0
    predictions, out = tmp_path / "oracle", tmp_path / "metrics.json"
    reference_main(["oracle", "--benchmark", str(root), "--output", str(predictions)])
    argv = ["--benchmark", str(root), "--predictions", str(predictions), "--output", str(out)]
    assert evaluate_main([*argv, "--resamples", "20"]) == 0
    metrics = json.loads(out.read_text())
    assert metrics["overall"]["metrics"]["critical.f1"] == 1.0
    assert "degradation_level" in json.dumps(metrics)


@pytest.mark.parametrize("argv", [["--levels", "2", "--no-png"], ["--levels", "5"]])
def test_cli_refuses_bad_levels(tmp_path: Path, argv: list[str]) -> None:
    base = ["--output", str(tmp_path / "b"), "--split", "dev", "--seeds", "100000"]
    try:
        code = generate_main([*base, *argv])
    except SystemExit as exc:  # argparse rejects an unknown level
        code = int(exc.code or 0)
    assert code == 2
    assert not (tmp_path / "b" / "manifest.jsonl").exists()
