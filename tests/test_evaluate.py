"""Evaluator self-tests: hand-written predictions with known scores (spec P1.0)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from drawing_extraction.evaluate import (
    COUNT_KEYS,
    Benchmark,
    BenchmarkError,
    Sheet,
    build_report,
    combine_benchmarks,
    load_benchmark,
    load_prediction,
    sheet_counts,
    summarize,
)
from drawing_extraction.schema import LIST_FIELDS, TITLE_BLOCK_FIELDS, empty_record

Record = dict[str, Any]
EXAMPLE_PATH = (
    Path(__file__).resolve().parent.parent / "benchmarks" / "examples" / "example-record.json"
)


def metrics(*pairs: tuple[Record, Record]) -> dict[str, float | None]:
    matrix = np.array(
        [[sheet_counts(gt, pred, valid=True)[k] for k in COUNT_KEYS] for gt, pred in pairs],
        dtype=np.float64,
    )
    result: dict[str, float | None] = summarize(matrix, resamples=0, seed=0)["metrics"]
    return result


# --------------------------------------------------------------------------
# Extremes
# --------------------------------------------------------------------------


def test_perfect_prediction(example: Record) -> None:
    m = metrics((example, copy.deepcopy(example)))
    for prefix in ("critical", "tolerance_fit", "dimensions", "gdt", "datums", "surface_finish"):
        assert m[f"{prefix}.f1"] == 1.0, prefix
    assert m["bom.f1"] is None  # nothing to find, nothing predicted: undefined, not 1.0
    assert m["absent_field_fpr"] == 0.0
    for name in TITLE_BLOCK_FIELDS:
        assert m[f"title_block.{name}.exact_match"] == 1.0


def test_empty_prediction(example: Record) -> None:
    m = metrics((example, empty_record()))
    assert m["dimensions.recall"] == 0.0
    assert m["dimensions.precision"] is None
    assert m["critical.recall"] == 0.0
    assert m["absent_field_fpr"] == 0.0
    assert m["title_block.material.exact_match"] == 0.0


def test_one_hallucinated_field_gives_exact_fpr(example: Record) -> None:
    blank_gt = empty_record()  # 9 scalar + 5 list absent pairs
    pred = empty_record()
    pred["title_block"]["material"] = "S235JR"
    m = metrics((example, copy.deepcopy(example)), (blank_gt, pred))
    # example has exactly one absent pair (bom == []), blank sheet has 14.
    assert m["absent_field_fpr"] == pytest.approx(1 / 15)


def test_hallucinated_list_counts_once_as_absent_pair(example: Record) -> None:
    pred = copy.deepcopy(example)
    pred["bom"] = [
        {"item": "1", "part_number": None, "description": "Shaft", "quantity": 1, "material": None},
        {"item": "2", "part_number": None, "description": "Key", "quantity": 1, "material": None},
    ]
    m = metrics((example, pred))
    assert m["absent_field_fpr"] == 1.0
    assert m["bom.precision"] == 0.0


# --------------------------------------------------------------------------
# Exactness rules
# --------------------------------------------------------------------------


def _fit_index(record: Record) -> int:
    return next(
        i for i, d in enumerate(record["dimensions"]) if (d["tolerance"] or {}).get("type") == "fit"
    )


def test_fit_case_is_significant(example: Record) -> None:
    pred = copy.deepcopy(example)
    pred["dimensions"][_fit_index(pred)]["tolerance"]["designation"] = "H6"
    counts = sheet_counts(example, pred, valid=True)
    assert (counts["tolerance_fit.tp"], counts["tolerance_fit.fp"], counts["tolerance_fit.fn"]) == (
        3,
        1,
        1,
    )


def test_whitespace_never_counts_but_case_does(example: Record) -> None:
    """Evaluator 1.2.0 (owner, 2026-12-04): spacing is not a reading error."""
    gt = copy.deepcopy(example)
    gt["dimensions"].append(
        {"kind": "thread", "nominal": "12", "count": 2, "tolerance": None,
         "thread_designation": "M12 x 1.75 - 6H", "angle": None}
    )  # fmt: skip
    pred = copy.deepcopy(gt)
    pred["dimensions"][-1]["thread_designation"] = "M12X1.75 6H"
    pred["title_block"]["material"] = "C45 E"  # GT "C45E"
    m = metrics((gt, pred))
    assert m["dimensions.f1"] == 1.0
    assert m["title_block.material.exact_match"] == 1.0
    pred["dimensions"][-1]["thread_designation"] = "M12x1.75 6h"
    assert metrics((gt, pred))["dimensions.f1"] != 1.0


def test_decimal_comma_matches(example: Record) -> None:
    pred = copy.deepcopy(example)
    pred["dimensions"][1]["tolerance"]["value"] = "0,1"
    assert metrics((example, pred))["tolerance_fit.f1"] == 1.0


def test_trailing_zero_mismatch(example: Record) -> None:
    pred = copy.deepcopy(example)
    pred["dimensions"][1]["tolerance"]["value"] = "0.10"
    assert metrics((example, pred))["tolerance_fit.f1"] == pytest.approx(0.75)


def test_plus_minus_deviation_equals_symmetric(example: Record) -> None:
    pred = copy.deepcopy(example)
    pred["dimensions"][1]["tolerance"] = {"type": "deviation", "upper": "+0.1", "lower": "-0.1"}
    assert metrics((example, pred))["tolerance_fit.f1"] == 1.0


def test_asymmetric_deviation_is_not_symmetric(example: Record) -> None:
    pred = copy.deepcopy(example)
    pred["dimensions"][1]["tolerance"] = {"type": "deviation", "upper": "0.1", "lower": "-0.2"}
    assert metrics((example, pred))["tolerance_fit.f1"] == pytest.approx(0.75)


def test_whole_item_must_match(example: Record) -> None:
    pred = copy.deepcopy(example)
    pred["dimensions"][4]["count"] = 1  # "4x" dropped
    counts = sheet_counts(example, pred, valid=True)
    assert (counts["dimensions.tp"], counts["dimensions.fp"], counts["dimensions.fn"]) == (7, 1, 1)


def test_gdt_datum_order_is_significant(example: Record) -> None:
    pred = copy.deepcopy(example)
    pred["gdt"][1]["datums"] = ["B", "A"]
    counts = sheet_counts(example, pred, valid=True)
    assert counts["gdt.tp"] == 1


def test_duplicates_count_by_multiplicity() -> None:
    dim = {"kind": "linear", "nominal": "10", "count": 1, "tolerance": None,
           "thread_designation": None, "angle": None}  # fmt: skip
    gt, pred = empty_record(), empty_record()
    gt["dimensions"] = [dim, dim]
    pred["dimensions"] = [dim, dim, dim]
    counts = sheet_counts(gt, pred, valid=True)
    assert (counts["dimensions.tp"], counts["dimensions.fp"], counts["dimensions.fn"]) == (2, 1, 0)


def test_wrong_material_is_miss_and_false_positive(example: Record) -> None:
    pred = copy.deepcopy(example)
    pred["title_block"]["material"] = "C45"
    counts = sheet_counts(example, pred, valid=True)
    assert counts["critical.fp"] == 1
    assert counts["critical.fn"] == 1
    assert counts["absent.fp"] == 0  # material is present in ground truth


@settings(max_examples=50, deadline=None)
@given(st.randoms(use_true_random=False))
def test_list_order_does_not_matter(rnd: Any) -> None:
    gt = json.loads(EXAMPLE_PATH.read_text())
    pred = copy.deepcopy(gt)
    for name in LIST_FIELDS:
        rnd.shuffle(pred[name])
    assert sheet_counts(gt, pred, valid=True) == sheet_counts(gt, gt, valid=True)


# --------------------------------------------------------------------------
# Invalid predictions
# --------------------------------------------------------------------------


def test_missing_and_invalid_predictions_score_as_empty(tmp_path: Path, example: Record) -> None:
    record, errors = load_prediction(tmp_path / "nope.json")
    assert errors == ["missing prediction file"]
    assert record == empty_record()

    (tmp_path / "bad.json").write_text("{not json")
    assert load_prediction(tmp_path / "bad.json")[1]

    wrong = copy.deepcopy(example)
    wrong["dimensions"][0]["kind"] = "length"
    (tmp_path / "wrong.json").write_text(json.dumps(wrong))
    record, errors = load_prediction(tmp_path / "wrong.json")
    assert errors
    assert record == empty_record()


# --------------------------------------------------------------------------
# Bootstrap and report
# --------------------------------------------------------------------------


def _benchmark(example: Record, n: int = 6) -> Benchmark:
    sheets = []
    for i in range(n):
        record = copy.deepcopy(example) if i % 2 == 0 else empty_record()
        meta = {"split": "test", "source": "synthetic" if i < 4 else "human"}
        sheets.append(Sheet(f"s{i}", meta, record))
    return Benchmark("test-0", sheets)


def test_bootstrap_is_deterministic_and_brackets_point(example: Record, tmp_path: Path) -> None:
    from drawing_extraction.evaluate import evaluate_sheets

    bench = _benchmark(example)
    for sheet in bench.sheets:
        pred = copy.deepcopy(sheet.record)
        if sheet.sheet_id == "s0":
            pred["dimensions"] = pred["dimensions"][:4]
        (tmp_path / f"{sheet.sheet_id}.json").write_text(json.dumps(pred))
    results = evaluate_sheets(bench, tmp_path)
    a = build_report(bench, results, predictions=tmp_path, resamples=200, seed=7)
    b = build_report(bench, results, predictions=tmp_path, resamples=200, seed=7)
    assert a == b
    point = a["overall"]["metrics"]["critical.f1"]
    ci = a["overall"]["ci95"]["critical.f1"]
    assert ci["low"] <= point <= ci["high"]
    assert set(a["breakdowns"]) == {"source", "split"}
    assert a["breakdowns"]["source"]["human"]["n_sheets"] == 2


def _write_benchmark(root: Path, sheets: list[tuple[str, dict[str, Any], Record]]) -> None:
    (root / "records").mkdir(parents=True)
    (root / "benchmark.json").write_text(
        json.dumps({"benchmark_version": "fixture-1", "schema_version": "drawing-extraction/v1"})
    )
    rows = []
    for sheet_id, meta, record in sheets:
        rows.append(json.dumps({"sheet_id": sheet_id, **meta}))
        (root / "records" / f"{sheet_id}.json").write_text(json.dumps(record))
    (root / "manifest.jsonl").write_text("\n".join(rows) + "\n")


def test_invalid_ground_truth_is_refused(tmp_path: Path, example: Record) -> None:
    example["dimensions"][0]["nominal"] = "120,0"  # valid prediction spelling, not canonical
    _write_benchmark(tmp_path / "b", [("s0", {"split": "test"}, example)])
    with pytest.raises(BenchmarkError, match="not canonical"):
        load_benchmark(tmp_path / "b")


def test_cli_reference_predictors_hit_metric_extremes(tmp_path: Path, example: Record) -> None:
    from drawing_extraction.cli import evaluate_main, reference_main

    bench = tmp_path / "bench"
    _write_benchmark(
        bench,
        [
            ("a", {"split": "test", "source": "synthetic"}, example),
            ("b", {"split": "test", "source": "synthetic"}, empty_record()),
            ("c", {"split": "dev", "source": "human"}, example),
        ],
    )
    for kind in ("oracle", "empty"):
        assert (
            reference_main([kind, "--benchmark", str(bench), "--output", str(tmp_path / kind)]) == 0
        )
        out = tmp_path / f"{kind}.json"
        args = [
            *("--benchmark", str(bench)),
            *("--predictions", str(tmp_path / kind)),
            *("--output", str(out)),
            *("--split", "test"),
            *("--per-sheet", str(tmp_path / f"{kind}.jsonl")),
            *("--resamples", "50"),
        ]
        assert evaluate_main(args) == 0
        report = json.loads(out.read_text())
        m = report["overall"]["metrics"]
        assert report["overall"]["n_sheets"] == 2
        assert report["predictions"]["valid"] == 2
        assert report["predictions"]["extra_files_ignored"] == 0  # dev sheet "c" is not "extra"
        assert m["schema_validity_rate"] == 1.0
        assert m["absent_field_fpr"] == 0.0
        if kind == "oracle":
            assert m["critical.f1"] == 1.0
            assert m["tolerance_fit.f1"] == 1.0
        else:
            assert m["critical.recall"] == 0.0
            assert m["critical.precision"] is None
        assert len((tmp_path / f"{kind}.jsonl").read_text().splitlines()) == 2


# -- cluster bootstrap (spec P1.0d) ------------------------------------------


def _scored(example: Record, tmp_path: Path, bench: Benchmark) -> list[Any]:
    from drawing_extraction.evaluate import evaluate_sheets

    for sheet in bench.sheets:
        pred = copy.deepcopy(sheet.record)
        if sheet.sheet_id.startswith(("s0", "s3")):
            pred["dimensions"] = pred["dimensions"][:4]
        (tmp_path / f"{sheet.sheet_id}.json").write_text(json.dumps(pred))
    return evaluate_sheets(bench, tmp_path)


def test_singleton_clusters_reproduce_sheet_bootstrap(example: Record, tmp_path: Path) -> None:
    plain = _benchmark(example)
    named = Benchmark(
        "test-0",
        [Sheet(s.sheet_id, {**s.meta, "cluster": s.sheet_id}, s.record) for s in plain.sheets],
    )
    a = build_report(plain, _scored(example, tmp_path, plain), predictions=tmp_path, resamples=300)
    b = build_report(named, _scored(example, tmp_path, named), predictions=tmp_path, resamples=300)
    assert a["overall"] == b["overall"]
    assert a["breakdowns"] == b["breakdowns"]
    assert "cluster" not in b["breakdowns"]


def test_paired_twins_do_not_narrow_the_interval(example: Record, tmp_path: Path) -> None:
    """Doubling every sheet into a cluster of two must give the undoubled intervals."""
    single = _benchmark(example)
    doubled = Benchmark(
        "test-0",
        [
            Sheet(f"{s.sheet_id}{twin}", {**s.meta, "cluster": s.sheet_id}, s.record)
            for s in single.sheets
            for twin in ("", "-d1")
        ],
    )
    a = build_report(single, _scored(example, tmp_path, single), predictions=tmp_path)
    b = build_report(doubled, _scored(example, tmp_path, doubled), predictions=tmp_path)
    for name, ci in a["overall"]["ci95"].items():
        assert b["overall"]["ci95"][name] == pytest.approx(ci), name
    assert a["overall"]["metrics"] == pytest.approx(b["overall"]["metrics"])
    # Treating the twins as independent would narrow the interval.
    unpaired = Benchmark(
        "test-0",
        [
            Sheet(s.sheet_id, {k: v for k, v in s.meta.items() if k != "cluster"}, s.record)
            for s in doubled.sheets
        ],
    )
    c = build_report(unpaired, _scored(example, tmp_path, unpaired), predictions=tmp_path)
    wide = b["overall"]["ci95"]["critical.f1"]
    narrow = c["overall"]["ci95"]["critical.f1"]
    assert narrow["high"] - narrow["low"] < wide["high"] - wide["low"]


def test_combine_benchmarks_joins_parts_and_refuses_overlap(
    tmp_path: Path, example: Record
) -> None:
    for name, ids, source in (("syn", ["a", "b"], "synthetic"), ("hum", ["h"], "human")):
        _write_benchmark(
            tmp_path / name, [(i, {"split": "test", "source": source}, example) for i in ids]
        )
        info = json.loads((tmp_path / name / "benchmark.json").read_text())
        (tmp_path / name / "benchmark.json").write_text(json.dumps({**info, "split": "test"}))
    out = tmp_path / "out"
    n = combine_benchmarks([tmp_path / "syn", tmp_path / "hum"], out, {"benchmark_version": "x+y"})
    assert n == 3
    bench = load_benchmark(out, split="test")
    assert [s.sheet_id for s in bench.sheets] == ["a", "b", "h"]
    assert [s.meta["source"] for s in bench.sheets] == ["synthetic", "synthetic", "human"]
    info = json.loads((out / "benchmark.json").read_text())
    assert info["benchmark_version"] == "x+y" and len(info["parts"]) == 2
    with pytest.raises(BenchmarkError, match="two parts"):
        combine_benchmarks([tmp_path / "syn", tmp_path / "syn"], tmp_path / "out2", {})
