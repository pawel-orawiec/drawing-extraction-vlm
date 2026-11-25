"""Synthetic generator: validity, text layer, determinism, mutations (specs P1.0a, P1.0b)."""

from __future__ import annotations

import copy
import functools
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
from drawing_extraction.synth.fonts import (
    DEJAVU,
    GLYPH_FONT,
    LIBERATION,
    NOTO_ITALIC,
    FontSet,
    MissingGlyphError,
    runs,
)
from drawing_extraction.synth.generate import (
    GeneratedSheet,
    GenerationError,
    check_seed,
    check_template,
    degrade_sheet,
    generate_sheet,
    sha256,
)
from drawing_extraction.textlayer import check_pdf

# Acceptance seeds per template; held-out templates only ever produce test seeds.
ACCEPTANCE_SEEDS = {
    "iso_a3_v1": range(100_000, 100_100),
    "iso_a3_h1": range(200_000, 200_100),
    "asme_b_h1": range(200_000, 200_100),
    "iso_a3_s1": range(150_000, 150_100),  # selection: dev seeds only (spec P1.2a)
}
GOLDEN = Path(__file__).resolve().parent / "data" / "generator_golden.json"
GOLDEN_SHEETS = (
    ("iso_a3_v1", 100_000),
    ("iso_a3_v1", 100_001),
    ("iso_a3_v1", 100_002),
    ("iso_a3_h1", 200_000),
    ("asme_b_h1", 200_000),
    ("iso_a3_s1", 150_000),
)
# Degraded variants pinned by (template, seed, level) (spec P1.0c).
GOLDEN_DEGRADED = (("iso_a3_v1", 100_000, 3), ("asme_b_h1", 200_000, 2))

Record = dict[str, Any]

ALL_HARD_CASES = {
    "fit",
    "stacked_deviation",
    "limits",
    "gdt_modifier",
    "three_datum_frame",
    "multi_row_bom",
    "count_prefix",
    "absent_fields",
}
ISO_COVERAGE = {
    "tolerances": {"symmetric", "deviation", "limits", "fit"},
    "kinds": {"linear", "diameter", "radius", "chamfer", "thread"},
    "hard_cases": ALL_HARD_CASES,
    "units": {"mm"},
}
# Inch sheets carry no ISO 286 fits and, in this slice, no threads (spec P1.0b).
EXPECTED_COVERAGE = {
    "iso_a3_v1": ISO_COVERAGE,
    "iso_a3_h1": ISO_COVERAGE,
    "iso_a3_s1": ISO_COVERAGE,
    "asme_b_h1": {
        "tolerances": {"symmetric", "deviation", "limits"},
        "kinds": {"linear", "diameter", "radius", "chamfer"},
        "hard_cases": ALL_HARD_CASES - {"fit"},
        "units": {"in"},
    },
}


@functools.cache
def _generated(template: str) -> tuple[GeneratedSheet, ...]:
    return tuple(generate_sheet(template, seed, png=False) for seed in ACCEPTANCE_SEEDS[template])


@pytest.fixture(scope="module", params=list(ACCEPTANCE_SEEDS))
def template(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(scope="module")
def sheets(template: str) -> tuple[GeneratedSheet, ...]:
    return _generated(template)


def find(sheets: tuple[GeneratedSheet, ...], predicate: Callable[[Record], bool]) -> GeneratedSheet:
    for sheet in sheets:
        if predicate(sheet.record):
            return sheet
    pytest.fail("no acceptance sheet has the required feature")


# -- acceptance --------------------------------------------------------------


def test_records_are_valid_ground_truth(sheets: tuple[GeneratedSheet, ...]) -> None:
    for sheet in sheets:
        assert ground_truth_errors(sheet.record) == [], sheet.sheet_id


def test_text_layer_passes_for_every_sheet(sheets: tuple[GeneratedSheet, ...]) -> None:
    failures = {}
    for sheet in sheets:
        report = check_pdf(sheet.record, sheet.pdf)
        if not report.ok:
            failures[sheet.sheet_id] = report.errors()
    assert failures == {}


def test_coverage_of_hard_cases(template: str, sheets: tuple[GeneratedSheet, ...]) -> None:
    """The acceptance seeds exercise every tolerance type and hard case the template has."""
    expected = EXPECTED_COVERAGE[template]
    tolerance_types = {
        d["tolerance"]["type"]
        for s in sheets
        for d in s.record["dimensions"]
        if d["tolerance"] is not None
    }
    assert tolerance_types == expected["tolerances"]
    kinds = {d["kind"] for s in sheets for d in s.record["dimensions"]}
    assert kinds == expected["kinds"]
    cases = {c for s in sheets for c in s.meta["hard_cases"]}
    assert cases == expected["hard_cases"]
    assert {s.record["title_block"]["units"] for s in sheets} == expected["units"]
    groups = {s.meta["template_group"] for s in sheets}
    expected_group = {"iso_a3_v1": "seen", "iso_a3_s1": "selection"}.get(template, "held_out")
    assert groups == {expected_group}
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


@pytest.mark.parametrize(
    ("template_id", "seed"),
    [
        ("iso_a3_v1", 100_000),
        ("iso_a3_v1", 100_017),
        ("iso_a3_v1", 100_042),
        ("iso_a3_v1", 100_063),
        ("iso_a3_v1", 100_099),
        ("iso_a3_h1", 200_011),
        ("iso_a3_h1", 200_077),
        ("asme_b_h1", 200_011),
        ("asme_b_h1", 200_077),
        ("iso_a3_s1", 150_011),
        ("iso_a3_s1", 150_077),
    ],
)
def test_regeneration_is_byte_identical(template_id: str, seed: int) -> None:
    first, second = generate_sheet(template_id, seed), generate_sheet(template_id, seed)
    assert _hashes(first) == _hashes(second)


def test_golden_hashes() -> None:
    """Pinned outputs. A mismatch means output changed: bump GENERATOR_VERSION and
    regenerate tests/data/generator_golden.json (see its `how` field)."""
    golden = json.loads(GOLDEN.read_text())
    assert golden["generator_version"] == GENERATOR_VERSION
    for sheet_id, expected in golden["sheets"].items():
        template_id, seed = sheet_id.rsplit("-", 1)
        assert _hashes(generate_sheet(template_id, int(seed))) == expected, sheet_id
    assert set(golden["degraded"]) == {f"{t}-{s:07d}-d{lv}" for t, s, lv in GOLDEN_DEGRADED}
    for template_id, seed, level in GOLDEN_DEGRADED:
        sheet = degrade_sheet(generate_sheet(template_id, seed), level)
        assert sha256(sheet.png) == golden["degraded"][sheet.sheet_id], sheet.sheet_id


@pytest.mark.parametrize(
    ("template_id", "seed", "size_in"),
    [("iso_a3_v1", 100_000, (420 / 25.4, 297 / 25.4)), ("asme_b_h1", 200_000, (17, 11))],
)
def test_png_is_reference_resolution_grayscale(
    template_id: str, seed: int, size_in: tuple[float, float]
) -> None:
    image = Image.open(io.BytesIO(generate_sheet(template_id, seed).png))
    assert image.mode == "L"
    assert abs(image.width - size_in[0] * 200) <= 1
    assert abs(image.height - size_in[1] * 200) <= 1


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
    template: str,
    sheets: tuple[GeneratedSheet, ...],
    name: str,
    has_feature: Callable[[Record], bool],
    mutate: Callable[[Record], None],
) -> None:
    if name.startswith("fit") and "fit" not in EXPECTED_COVERAGE[template]["tolerances"]:
        pytest.skip(f"{template} prints no fits")
    sheet = find(sheets, has_feature)
    record = copy.deepcopy(sheet.record)
    mutate(record)
    assert not check_pdf(record, sheet.pdf).ok, f"{name} on {sheet.sheet_id} went undetected"


# -- fonts, layout and seed policy -------------------------------------------


@pytest.mark.parametrize("fonts", [DEJAVU, LIBERATION, NOTO_ITALIC], ids=lambda f: f.text)
def test_every_drafting_symbol_has_a_glyph(fonts: FontSet) -> None:
    symbols = [*GDT_SYMBOL.values(), *MATERIAL_CONDITION_SYMBOL.values()]
    for char in [*symbols, DIAMETER, PLUS_MINUS, DEGREE, "\u00d7", *GLYPH_FONT, *fonts.glyphs]:
        assert runs(char, fonts), char  # raises MissingGlyphError on tofu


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


@pytest.mark.parametrize("split", ["dev", "train"])
@pytest.mark.parametrize("template_id", ["iso_a3_h1", "asme_b_h1"])
def test_held_out_template_is_refused_outside_test(template_id: str, split: str) -> None:
    with pytest.raises(GenerationError, match="held out"):
        check_template(split, template_id)
    check_template("test", template_id)


@pytest.mark.parametrize("split", ["train", "test"])
def test_selection_template_is_refused_outside_dev(split: str) -> None:
    with pytest.raises(GenerationError, match="selection"):
        check_template(split, "iso_a3_s1")
    check_template("dev", "iso_a3_s1")


def test_cli_refuses_held_out_template_for_dev(tmp_path: Path) -> None:
    argv = ["--output", str(tmp_path), "--split", "dev", "--seeds", "100000", "--no-png"]
    assert generate_main([*argv, "--template", "iso_a3_h1"]) == 2
    assert not (tmp_path / "manifest.jsonl").exists()


@pytest.mark.parametrize(
    ("split", "seed"), [("dev", 99_999), ("dev", 200_000), ("test", 1_000_000), ("train", 5)]
)
def test_seed_outside_split_range_is_refused(split: str, seed: int) -> None:
    with pytest.raises(GenerationError):
        check_seed(split, seed)


# -- end to end: CLI, benchmark layout, evaluator -----------------------------


@pytest.mark.parametrize(
    ("template_id", "split", "low"),
    [("iso_a3_v1", "dev", 100_000), ("asme_b_h1", "test", 200_000)],
)
def test_cli_builds_a_benchmark_the_evaluator_accepts(
    tmp_path: Path, template_id: str, split: str, low: int
) -> None:
    root = tmp_path / "bench"
    seeds = f"{low}:{low + 5}"
    argv = ["--output", str(root), "--split", split, "--seeds", seeds, "--template", template_id]
    assert generate_main(argv) == 0
    first = f"{template_id}-{low:07d}"
    assert (root / "sheets" / first / "sheet.png").is_file()
    benchmark = load_benchmark(root)
    assert len(benchmark.sheets) == 5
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
    path = root / "records" / f"{first}.json"
    record = json.loads(path.read_text())
    record["title_block"]["title"] = "Not on the sheet"
    path.write_text(json.dumps(record))
    assert textlayer_main(["--benchmark", str(root)]) == 1


def test_cli_refuses_an_existing_benchmark(tmp_path: Path) -> None:
    argv = ["--output", str(tmp_path), "--split", "dev", "--seeds", "100000", "--no-png"]
    assert generate_main(argv) == 0
    assert generate_main(argv) == 2


def write_golden() -> None:
    golden = {
        "generator_version": GENERATOR_VERSION,
        "how": "uv run python tests/test_generator.py --update-golden (after bumping the version)",
        "sheets": {
            f"{template_id}-{seed:07d}": _hashes(generate_sheet(template_id, seed))
            for template_id, seed in GOLDEN_SHEETS
        },
        "degraded": {
            f"{template_id}-{seed:07d}-d{level}": sha256(
                degrade_sheet(generate_sheet(template_id, seed), level).png
            )
            for template_id, seed, level in GOLDEN_DEGRADED
        },
    }
    GOLDEN.write_text(json.dumps(golden, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--update-golden"]:
        write_golden()
        print(f"wrote {GOLDEN}")
