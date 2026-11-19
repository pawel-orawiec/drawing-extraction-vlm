"""Synthetic generator: validity, text layer, determinism, mutations (spec P1.0a)."""

from __future__ import annotations

import copy
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from drawing_extraction.cli import evaluate_main, generate_main, reference_main, textlayer_main
from drawing_extraction.evaluate import load_benchmark
from drawing_extraction.iso_symbols import (
    DEGREE,
    DIAMETER,
    GDT_SYMBOL,
    MATERIAL_CONDITION_SYMBOL,
    PLUS_MINUS,
)
from drawing_extraction.schema import ground_truth_errors
from drawing_extraction.synth import GENERATOR_VERSION
from drawing_extraction.synth.draw import Box, collisions
from drawing_extraction.synth.fonts import GLYPH_FONT, MissingGlyphError, runs
from drawing_extraction.synth.generate import (
    GeneratedSheet,
    GenerationError,
    check_seed,
    generate_sheet,
    sha256,
)
from drawing_extraction.textlayer import check_pdf

TEMPLATE = "iso_a3_v1"
ACCEPTANCE_SEEDS = range(100_000, 100_100)
GOLDEN = Path(__file__).resolve().parent / "data" / "generator_golden.json"

Record = dict[str, Any]


@pytest.fixture(scope="module")
def sheets() -> list[GeneratedSheet]:
    return [generate_sheet(TEMPLATE, seed, png=False) for seed in ACCEPTANCE_SEEDS]


def find(sheets: list[GeneratedSheet], predicate: Callable[[Record], bool]) -> GeneratedSheet:
    for sheet in sheets:
        if predicate(sheet.record):
            return sheet
    pytest.fail("no acceptance sheet has the required feature")


# -- acceptance --------------------------------------------------------------


def test_records_are_valid_ground_truth(sheets: list[GeneratedSheet]) -> None:
    for sheet in sheets:
        assert ground_truth_errors(sheet.record) == [], sheet.sheet_id


def test_text_layer_passes_for_every_sheet(sheets: list[GeneratedSheet]) -> None:
    failures = {}
    for sheet in sheets:
        report = check_pdf(sheet.record, sheet.pdf)
        if not report.ok:
            failures[sheet.sheet_id] = report.errors()
    assert failures == {}


def test_coverage_of_hard_cases(sheets: list[GeneratedSheet]) -> None:
    """The acceptance seeds exercise every tolerance type and every hard case."""
    tolerance_types = {
        d["tolerance"]["type"]
        for s in sheets
        for d in s.record["dimensions"]
        if d["tolerance"] is not None
    }
    assert tolerance_types == {"symmetric", "deviation", "limits", "fit"}
    kinds = {d["kind"] for s in sheets for d in s.record["dimensions"]}
    assert kinds == {"linear", "diameter", "radius", "chamfer", "thread"}
    cases = {c for s in sheets for c in s.meta["hard_cases"]}
    assert cases == {
        "fit",
        "stacked_deviation",
        "limits",
        "gdt_modifier",
        "three_datum_frame",
        "multi_row_bom",
        "count_prefix",
        "absent_fields",
    }
    for field in ("material", "general_tolerance", "revision"):
        assert any(s.record["title_block"][field] is None for s in sheets), field
    assert any(not s.record["gdt"] for s in sheets)
    assert any(not s.record["surface_finish"] for s in sheets)
    assert any(f["count"] > 1 for s in sheets for f in s.record["surface_finish"])


# -- determinism -------------------------------------------------------------


def _hashes(sheet: GeneratedSheet) -> dict[str, str]:
    return {
        "record": sha256(json.dumps(sheet.record, sort_keys=True).encode()),
        "pdf": sha256(sheet.pdf),
        "png": sha256(sheet.png),
    }


@pytest.mark.parametrize("seed", [100_000, 100_017, 100_042, 100_063, 100_099])
def test_regeneration_is_byte_identical(seed: int) -> None:
    first, second = generate_sheet(TEMPLATE, seed), generate_sheet(TEMPLATE, seed)
    assert _hashes(first) == _hashes(second)


def test_golden_hashes() -> None:
    """Pinned outputs. A mismatch means output changed: bump GENERATOR_VERSION and
    regenerate tests/data/generator_golden.json (see its `how` field)."""
    golden = json.loads(GOLDEN.read_text())
    assert golden["generator_version"] == GENERATOR_VERSION
    for seed, expected in golden["sheets"].items():
        assert _hashes(generate_sheet(TEMPLATE, int(seed))) == expected, seed


def test_png_is_reference_resolution_grayscale() -> None:
    image = Image.open(io.BytesIO(generate_sheet(TEMPLATE, 100_000).png))
    assert image.mode == "L"
    assert abs(image.width - 420 / 25.4 * 200) <= 1
    assert abs(image.height - 297 / 25.4 * 200) <= 1


# -- the check detects wrong labels (mutation tests) -------------------------


def _tolerance_of(kind: str) -> Callable[[Record], bool]:
    return lambda r: any(
        d["tolerance"] is not None and d["tolerance"]["type"] == kind for d in r["dimensions"]
    )


def _first_dim(record: Record, kind: str) -> dict[str, Any]:
    return next(
        d
        for d in record["dimensions"]
        if d["tolerance"] is not None and d["tolerance"]["type"] == kind
    )


def _mutate_symmetric(r: Record) -> None:
    _first_dim(r, "symmetric")["tolerance"]["value"] = "0.777"


def _mutate_deviation(r: Record) -> None:
    tol = _first_dim(r, "deviation")["tolerance"]
    tol["lower"] = "-0.987" if tol["lower"] != "-0.987" else "-0.986"


def _mutate_fit_case(r: Record) -> None:
    tol = _first_dim(r, "fit")["tolerance"]
    tol["designation"] = tol["designation"].swapcase()


def _mutate_limits(r: Record) -> None:
    _first_dim(r, "limits")["tolerance"]["min"] = "0.123"


def _mutate_nominal(r: Record) -> None:
    r["dimensions"][0]["nominal"] = "987.6"


def _mutate_count(r: Record) -> None:
    next(d for d in r["dimensions"] if d["count"] > 1)["count"] = 1


def _mutate_datum(r: Record) -> None:
    next(f for f in r["gdt"] if f["datums"])["datums"][0] = "D"


def _mutate_gdt_tolerance(r: Record) -> None:
    r["gdt"][0]["tolerance"] = "0.789"


def _mutate_modifier(r: Record) -> None:
    frame = next(f for f in r["gdt"] if f["material_condition"])
    frame["material_condition"] = "L" if frame["material_condition"] == "M" else "M"


def _mutate_finish_count(r: Record) -> None:
    r["surface_finish"][0]["count"] += 1


def _mutate_title(r: Record) -> None:
    r["title_block"]["drawing_number"] += "X"


def _mutate_bom(r: Record) -> None:
    r["bom"][-1]["quantity"] = 97


def _drop_gdt(r: Record) -> None:
    r["gdt"], r["datums"] = [], []


MUTATIONS: list[tuple[str, Callable[[Record], bool], Callable[[Record], None]]] = [
    ("symmetric value", _tolerance_of("symmetric"), _mutate_symmetric),
    ("deviation lower", _tolerance_of("deviation"), _mutate_deviation),
    ("fit case H7->h7", _tolerance_of("fit"), _mutate_fit_case),
    ("limits min", _tolerance_of("limits"), _mutate_limits),
    ("nominal", lambda r: True, _mutate_nominal),
    ("count prefix", lambda r: any(d["count"] > 1 for d in r["dimensions"]), _mutate_count),
    ("datum reference", lambda r: any(f["datums"] for f in r["gdt"]), _mutate_datum),
    ("gdt tolerance", lambda r: bool(r["gdt"]), _mutate_gdt_tolerance),
    (
        "material modifier",
        lambda r: any(f["material_condition"] for f in r["gdt"]),
        _mutate_modifier,
    ),
    ("surface count", lambda r: bool(r["surface_finish"]), _mutate_finish_count),
    ("title field", lambda r: True, _mutate_title),
    ("bom quantity", lambda r: bool(r["bom"]), _mutate_bom),
    ("gdt printed but labelled absent", lambda r: bool(r["gdt"]), _drop_gdt),
]


@pytest.mark.parametrize(
    ("name", "has_feature", "mutate"), MUTATIONS, ids=[m[0] for m in MUTATIONS]
)
def test_wrong_label_fails_text_layer_check(
    sheets: list[GeneratedSheet],
    name: str,
    has_feature: Callable[[Record], bool],
    mutate: Callable[[Record], None],
) -> None:
    sheet = find(sheets, has_feature)
    record = copy.deepcopy(sheet.record)
    mutate(record)
    assert not check_pdf(record, sheet.pdf).ok, f"{name} on {sheet.sheet_id} went undetected"


# -- fonts, layout and seed policy -------------------------------------------


def test_every_drafting_symbol_has_a_glyph() -> None:
    symbols = [*GDT_SYMBOL.values(), *MATERIAL_CONDITION_SYMBOL.values()]
    for char in [*symbols, DIAMETER, PLUS_MINUS, DEGREE, *GLYPH_FONT]:
        assert runs(char), char  # raises MissingGlyphError on tofu


def test_missing_glyph_is_refused() -> None:
    with pytest.raises(MissingGlyphError):
        runs("漢")


def test_collision_detection() -> None:
    a = Box(0, 0, 10, 5, "a")
    frame = (0.0, 0.0, 100.0, 100.0)
    assert collisions([a, Box(5, 2, 15, 7, "b")], frame)
    assert not collisions([a, Box(5, 2, 15, 7, "a")], frame)  # same group
    assert not collisions([Box(0, 0, 10, 0.2, "a", "line"), Box(5, 0, 5.2, 9, "b", "line")], frame)
    assert collisions([Box(-1, 0, 5, 5, "a")], frame)


@pytest.mark.parametrize(
    ("split", "seed"), [("dev", 99_999), ("dev", 200_000), ("test", 1_000_000), ("train", 5)]
)
def test_seed_outside_split_range_is_refused(split: str, seed: int) -> None:
    with pytest.raises(GenerationError):
        check_seed(split, seed)


# -- end to end: CLI, benchmark layout, evaluator -----------------------------


def test_cli_builds_a_benchmark_the_evaluator_accepts(tmp_path: Path) -> None:
    root = tmp_path / "bench"
    assert generate_main(["--output", str(root), "--split", "dev", "--seeds", "100000:100006"]) == 0
    assert (root / "sheets" / "iso_a3_v1-0100000" / "sheet.png").is_file()
    benchmark = load_benchmark(root)
    assert len(benchmark.sheets) == 6
    assert textlayer_main(["--benchmark", str(root)]) == 0

    metrics = {}
    for kind in ("oracle", "empty"):
        predictions = tmp_path / kind
        reference_main([kind, "--benchmark", str(root), "--output", str(predictions)])
        out = tmp_path / f"{kind}.json"
        argv = ["--benchmark", str(root), "--predictions", str(predictions), "--output", str(out)]
        assert evaluate_main([*argv, "--resamples", "20"]) == 0
        metrics[kind] = json.loads(out.read_text())["overall"]["metrics"]
    assert metrics["oracle"]["critical.f1"] == 1.0
    assert metrics["oracle"]["absent_field_fpr"] == 0.0
    assert metrics["empty"]["critical.recall"] == 0.0
    assert metrics["empty"]["absent_field_fpr"] == 0.0

    # Tampering with a stored label fails the build.
    path = root / "records" / "iso_a3_v1-0100000.json"
    record = json.loads(path.read_text())
    record["title_block"]["title"] = "Not on the sheet"
    path.write_text(json.dumps(record))
    assert textlayer_main(["--benchmark", str(root)]) == 1


def test_cli_refuses_an_existing_benchmark(tmp_path: Path) -> None:
    argv = ["--output", str(tmp_path), "--split", "dev", "--seeds", "100000", "--no-png"]
    assert generate_main(argv) == 0
    assert generate_main(argv) == 2


def write_golden(seeds: tuple[int, ...] = (100_000, 100_001, 100_002)) -> None:
    golden = {
        "generator_version": GENERATOR_VERSION,
        "how": "uv run python tests/test_generator.py --update-golden (after bumping the version)",
        "sheets": {str(seed): _hashes(generate_sheet(TEMPLATE, seed)) for seed in seeds},
    }
    GOLDEN.write_text(json.dumps(golden, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--update-golden"]:
        write_golden()
        print(f"wrote {GOLDEN}")
