"""Deterministic evaluator for `drawing-extraction/v1` predictions (spec P1.0).

Scoring model
    - Each sheet is reduced to integer counts (true/false positives, misses,
      absent-field pairs, ...). All metrics are ratios of counts summed over
      sheets, so breakdowns and bootstrap resamples reuse the same counts.
    - List fields are compared as multisets of whole canonical items: an item
      counts only when every sub-field matches. A wrong item is both a false
      positive and a miss.
    - A prediction that is missing, not JSON, or schema-invalid is counted as
      invalid and scored as an empty record: it loses recall, never adds false
      positives. Schema validity is reported separately.
    - Undefined ratios (0/0) are reported as null, never as 0 or 1.
    - Bootstrap intervals resample clusters (manifest key `cluster`, e.g. a
      clean sheet and its degraded twin); a sheet without one is its own
      cluster. `cluster` is not a breakdown.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from drawing_extraction import EVALUATOR_VERSION, SCHEMA_VERSION
from drawing_extraction.normalize import canonical_decimal, text_key, thread_key
from drawing_extraction.schema import (
    LIST_FIELDS,
    TITLE_BLOCK_FIELDS,
    Record,
    empty_record,
    ground_truth_errors,
    schema_errors,
)

METRICS_SCHEMA = "drawing-extraction-metrics/v1"
DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 20261119
CONFIDENCE = 0.95

Floats = npt.NDArray[np.float64]

# --------------------------------------------------------------------------
# Canonical item keys
# --------------------------------------------------------------------------


def _dec(value: str) -> str:
    canonical = canonical_decimal(value)
    if canonical is None:  # unreachable for schema-valid input
        raise ValueError(f"not a decimal: {value!r}")
    return canonical


def _text(value: str | None) -> str | None:
    return None if value is None else text_key(value)


def tolerance_key(tol: Mapping[str, Any] | None) -> tuple[str, ...] | None:
    """Canonical tolerance. `+x/-x` deviation is the same zone as `±x`."""
    if tol is None:
        return None
    kind = tol["type"]
    if kind == "symmetric":
        return ("symmetric", _dec(tol["value"]))
    if kind == "deviation":
        upper, lower = _dec(tol["upper"]), _dec(tol["lower"])
        if lower == f"-{upper}":
            return ("symmetric", upper)
        return ("deviation", upper, lower)
    if kind == "limits":
        return ("limits", _dec(tol["max"]), _dec(tol["min"]))
    if kind == "fit":
        return ("fit", text_key(tol["designation"]))
    raise ValueError(f"unknown tolerance type {kind!r}")


def dimension_key(dim: Mapping[str, Any]) -> Hashable:
    thread = dim["thread_designation"]
    angle = dim["angle"]
    return (
        dim["kind"],
        _dec(dim["nominal"]),
        dim["count"],
        tolerance_key(dim["tolerance"]),
        None if thread is None else thread_key(thread),
        None if angle is None else _dec(angle),
    )


def gdt_key(frame: Mapping[str, Any]) -> Hashable:
    return (
        frame["characteristic"],
        _dec(frame["tolerance"]),
        frame["diameter_zone"],
        frame["material_condition"],
        tuple(frame["datums"]),
    )


def surface_finish_key(finish: Mapping[str, Any]) -> Hashable:
    return (finish["parameter"], _dec(finish["value"]), finish["count"])


def bom_key(row: Mapping[str, Any]) -> Hashable:
    return (
        text_key(row["item"]),
        _text(row["part_number"]),
        _text(row["description"]),
        row["quantity"],
        _text(row["material"]),
    )


ITEM_KEYS: dict[str, Callable[[Any], Hashable]] = {
    "dimensions": dimension_key,
    "gdt": gdt_key,
    "datums": lambda letter: letter,
    "surface_finish": surface_finish_key,
    "bom": bom_key,
}


def _match(gt: Iterable[Hashable], pred: Iterable[Hashable]) -> tuple[int, int, int]:
    gt_counts, pred_counts = Counter(gt), Counter(pred)
    tp = sum((gt_counts & pred_counts).values())
    return tp, sum(pred_counts.values()) - tp, sum(gt_counts.values()) - tp


# --------------------------------------------------------------------------
# Per-sheet counts
# --------------------------------------------------------------------------

COUNT_KEYS: tuple[str, ...] = (
    "valid",
    *(f"{name}.{c}" for name in LIST_FIELDS for c in ("tp", "fp", "fn")),
    *(f"tolerance_fit.{c}" for c in ("tp", "fp", "fn")),
    *(f"critical.{c}" for c in ("tp", "fp", "fn")),
    *(f"title_block.{name}.{c}" for name in TITLE_BLOCK_FIELDS for c in ("present", "correct")),
    "absent.pairs",
    "absent.fp",
)


def sheet_counts(gt: Record, pred: Record, *, valid: bool) -> dict[str, int]:
    """Integer counts for one sheet. `pred` must be schema-valid."""
    counts = dict.fromkeys(COUNT_KEYS, 0)
    counts["valid"] = int(valid)

    for name in LIST_FIELDS:
        key = ITEM_KEYS[name]
        tp, fp, fn = _match(map(key, gt[name]), map(key, pred[name]))
        counts[f"{name}.tp"], counts[f"{name}.fp"], counts[f"{name}.fn"] = tp, fp, fn

    toleranced_gt = [dimension_key(d) for d in gt["dimensions"] if d["tolerance"] is not None]
    toleranced_pred = [dimension_key(d) for d in pred["dimensions"] if d["tolerance"] is not None]
    tol_tp, tol_fp, tol_fn = _match(toleranced_gt, toleranced_pred)
    counts["tolerance_fit.tp"], counts["tolerance_fit.fp"], counts["tolerance_fit.fn"] = (
        tol_tp,
        tol_fp,
        tol_fn,
    )

    for name in TITLE_BLOCK_FIELDS:
        gt_value, pred_value = gt["title_block"][name], pred["title_block"][name]
        if gt_value is not None:
            counts[f"title_block.{name}.present"] = 1
            counts[f"title_block.{name}.correct"] = int(_scalar_equal(gt_value, pred_value))
        else:
            counts["absent.pairs"] += 1
            counts["absent.fp"] += int(pred_value is not None)

    for name in LIST_FIELDS:
        if not gt[name]:
            counts["absent.pairs"] += 1
            counts["absent.fp"] += int(bool(pred[name]))

    gt_mat, pred_mat = gt["title_block"]["material"], pred["title_block"]["material"]
    mat_correct = gt_mat is not None and _scalar_equal(gt_mat, pred_mat)
    mat_tp = int(mat_correct)
    mat_fn = int(gt_mat is not None and not mat_correct)
    mat_fp = int(pred_mat is not None and not mat_correct)
    counts["critical.tp"] = tol_tp + counts["gdt.tp"] + mat_tp
    counts["critical.fp"] = tol_fp + counts["gdt.fp"] + mat_fp
    counts["critical.fn"] = tol_fn + counts["gdt.fn"] + mat_fn
    return counts


def _scalar_equal(gt_value: str, pred_value: str | None) -> bool:
    return pred_value is not None and text_key(pred_value) == text_key(gt_value)


# --------------------------------------------------------------------------
# Metrics from summed counts (vectorized for bootstrap)
# --------------------------------------------------------------------------


def _ratio(num: Floats, den: Floats) -> Floats:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _prf(sums: Mapping[str, Floats], prefix: str) -> dict[str, Floats]:
    tp, fp, fn = sums[f"{prefix}.tp"], sums[f"{prefix}.fp"], sums[f"{prefix}.fn"]
    return {
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def metrics_from_sums(sums: Mapping[str, Floats], n_sheets: Floats) -> dict[str, Floats]:
    """Flat metric name -> values; NaN marks an undefined ratio."""
    out: dict[str, Floats] = {
        "schema_validity_rate": _ratio(sums["valid"], n_sheets),
        "absent_field_fpr": _ratio(sums["absent.fp"], sums["absent.pairs"]),
    }
    for prefix in ("critical", "tolerance_fit", *LIST_FIELDS):
        for metric, values in _prf(sums, prefix).items():
            out[f"{prefix}.{metric}"] = values
    for name in TITLE_BLOCK_FIELDS:
        out[f"title_block.{name}.exact_match"] = _ratio(
            sums[f"title_block.{name}.correct"], sums[f"title_block.{name}.present"]
        )
    return out


HEADLINE_METRICS = (
    "critical.f1",
    "tolerance_fit.f1",
    "absent_field_fpr",
    "schema_validity_rate",
)


def _support(sums: Mapping[str, float]) -> dict[str, int]:
    support = {
        f"{name}.gt_items": int(sums[f"{name}.tp"] + sums[f"{name}.fn"]) for name in LIST_FIELDS
    }
    support["tolerance_fit.gt_items"] = int(sums["tolerance_fit.tp"] + sums["tolerance_fit.fn"])
    support["critical.gt_items"] = int(sums["critical.tp"] + sums["critical.fn"])
    support["absent.pairs"] = int(sums["absent.pairs"])
    for name in TITLE_BLOCK_FIELDS:
        support[f"title_block.{name}.present"] = int(sums[f"title_block.{name}.present"])
    return support


CLUSTER_KEY = "cluster"


def summarize(
    matrix: Floats,
    *,
    resamples: int,
    seed: int,
    clusters: Sequence[Hashable] | None = None,
) -> dict[str, Any]:
    """Point metrics, support and bootstrap CIs for the rows of a count matrix.

    `clusters` labels each row; the bootstrap draws whole clusters. Without it
    every row is its own cluster.
    """
    n = matrix.shape[0]
    totals = matrix.sum(axis=0)
    sums = {key: totals[i : i + 1] for i, key in enumerate(COUNT_KEYS)}
    point = metrics_from_sums(sums, np.array([float(n)]))
    result: dict[str, Any] = {
        "n_sheets": n,
        "metrics": {name: _nullable(values[0]) for name, values in point.items()},
        "support": _support({k: float(v[0]) for k, v in sums.items()}),
    }
    if resamples > 0 and n > 0:
        if clusters is None:
            index = np.arange(n)
        else:
            labels = {label: i for i, label in enumerate(dict.fromkeys(clusters))}
            index = np.array([labels[label] for label in clusters])
        m = int(index.max()) + 1
        rng = np.random.default_rng(seed)
        cluster_weights = rng.multinomial(m, np.full(m, 1.0 / m), size=resamples)
        weights = cluster_weights[:, index].astype(np.float64)
        boot_totals = weights @ matrix
        boot_sums = {key: boot_totals[:, i] for i, key in enumerate(COUNT_KEYS)}
        boot = metrics_from_sums(boot_sums, weights.sum(axis=1))
        alpha = (1.0 - CONFIDENCE) / 2.0
        ci: dict[str, Any] = {}
        for name in HEADLINE_METRICS:
            values = boot[name][~np.isnan(boot[name])]
            if values.size == 0:
                ci[name] = None
                continue
            low, high = np.quantile(values, [alpha, 1.0 - alpha])
            ci[name] = {
                "low": float(low),
                "high": float(high),
                "defined_resamples": int(values.size),
            }
        result["ci95"] = ci
    return result


def _nullable(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


# --------------------------------------------------------------------------
# Benchmark I/O
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Sheet:
    sheet_id: str
    meta: dict[str, Any]
    record: Record


@dataclass(frozen=True)
class Benchmark:
    benchmark_version: str
    sheets: list[Sheet]
    # Every sheet id in the manifest, including those outside a selected split.
    manifest_ids: frozenset[str] = frozenset()


@dataclass
class SheetResult:
    sheet_id: str
    meta: dict[str, Any]
    counts: dict[str, int]
    errors: list[str] = field(default_factory=list)


class BenchmarkError(ValueError):
    """The ground truth itself is invalid; evaluation is refused."""


def combine_benchmarks(parts: Sequence[Path], output: Path, info: Mapping[str, Any]) -> int:
    """One evaluator root from built parts of the same split (spec P1.0f, "Outputs").

    Every file of every part is copied except `benchmark.json` and `manifest.jsonl`;
    the manifests are concatenated in part order and `benchmark.json` lists each
    part's own `benchmark.json` under `parts`. A file present in two parts, a
    sheet id present twice, or parts of different splits are refused. Returns the
    number of sheets.
    """
    infos = [json.loads((part / "benchmark.json").read_text()) for part in parts]
    splits = {i.get("split") for i in infos}
    if len(splits) != 1 or {i.get("schema_version") for i in infos} != {SCHEMA_VERSION}:
        raise BenchmarkError(f"parts differ in split or schema: {sorted(map(str, splits))}")
    rows: list[str] = []
    seen: set[str] = set()
    for part in parts:
        for line in (part / "manifest.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            sheet_id = json.loads(line)["sheet_id"]
            if sheet_id in seen:
                raise BenchmarkError(f"sheet {sheet_id!r} is in two parts")
            seen.add(sheet_id)
            rows.append(line)
        for src in sorted(p for p in part.rglob("*") if p.is_file()):
            rel = src.relative_to(part)
            if rel.parts in (("benchmark.json",), ("manifest.jsonl",)):
                continue
            dst = output / rel
            if dst.exists():
                raise BenchmarkError(f"{rel} is in two parts")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    combined = {**info, "split": splits.pop(), "schema_version": SCHEMA_VERSION, "parts": infos}
    (output / "benchmark.json").write_text(json.dumps(combined, indent=2) + "\n")
    (output / "manifest.jsonl").write_text("".join(f"{row}\n" for row in rows))
    return len(rows)


def load_benchmark(root: Path, *, split: str | None = None) -> Benchmark:
    """Load `benchmark.json`, `manifest.jsonl` and `records/<sheet_id>.json`."""
    info = json.loads((root / "benchmark.json").read_text())
    if info.get("schema_version") != SCHEMA_VERSION:
        raise BenchmarkError(
            f"benchmark schema_version {info.get('schema_version')!r} != {SCHEMA_VERSION!r}"
        )
    sheets: list[Sheet] = []
    seen: set[str] = set()
    problems: list[str] = []
    for line_no, line in enumerate((root / "manifest.jsonl").read_text().splitlines(), 1):
        if not line.strip():
            continue
        meta = json.loads(line)
        sheet_id = meta.get("sheet_id")
        if not isinstance(sheet_id, str) or not sheet_id:
            problems.append(f"manifest line {line_no}: missing sheet_id")
            continue
        if sheet_id in seen:
            problems.append(f"manifest line {line_no}: duplicate sheet_id {sheet_id!r}")
            continue
        seen.add(sheet_id)
        if split is not None and meta.get("split") != split:
            continue
        record = json.loads((root / "records" / f"{sheet_id}.json").read_text())
        problems.extend(f"{sheet_id}{error}" for error in ground_truth_errors(record))
        sheets.append(Sheet(sheet_id, {k: v for k, v in meta.items() if k != "sheet_id"}, record))
    if problems:
        raise BenchmarkError("invalid ground truth:\n  " + "\n  ".join(problems[:50]))
    return Benchmark(str(info["benchmark_version"]), sheets, frozenset(seen))


def load_prediction(path: Path) -> tuple[Record, list[str]]:
    """The prediction to score and its validity errors (empty list = valid)."""
    if not path.is_file():
        return empty_record(), ["missing prediction file"]
    try:
        record = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return empty_record(), [f"not valid JSON: {exc}"]
    errors = schema_errors(record)
    return (empty_record(), errors) if errors else (record, [])


def evaluate_sheets(benchmark: Benchmark, predictions: Path) -> list[SheetResult]:
    results = []
    for sheet in benchmark.sheets:
        pred, errors = load_prediction(predictions / f"{sheet.sheet_id}.json")
        counts = sheet_counts(sheet.record, pred, valid=not errors)
        results.append(SheetResult(sheet.sheet_id, sheet.meta, counts, errors))
    return results


def build_report(
    benchmark: Benchmark,
    results: Sequence[SheetResult],
    *,
    predictions: Path,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    group_by: Sequence[str] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    matrix = np.array([[r.counts[k] for k in COUNT_KEYS] for r in results], dtype=np.float64)
    matrix = matrix.reshape(len(results), len(COUNT_KEYS))
    if group_by is None:
        group_by = sorted({key for r in results for key in r.meta} - {CLUSTER_KEY})
    clusters = [r.meta.get(CLUSTER_KEY, f"sheet:{r.sheet_id}") for r in results]
    breakdowns: dict[str, dict[str, Any]] = {}
    for key in group_by:
        values = sorted({str(r.meta.get(key)) for r in results})
        breakdowns[key] = {}
        for value in values:
            rows = [str(r.meta.get(key)) == value for r in results]
            breakdowns[key][value] = summarize(
                matrix[rows],
                resamples=resamples,
                seed=seed,
                clusters=[c for c, keep in zip(clusters, rows, strict=True) if keep],
            )
    known = {f"{i}.json" for i in benchmark.manifest_ids | {s.sheet_id for s in benchmark.sheets}}
    extra = sorted(p.name for p in predictions.glob("*.json") if p.name not in known)
    return {
        "metrics_schema": METRICS_SCHEMA,
        "evaluator_version": EVALUATOR_VERSION,
        "schema_version": SCHEMA_VERSION,
        "benchmark_version": benchmark.benchmark_version,
        "provenance": dict(provenance or {}),
        "bootstrap": {
            "resamples": resamples,
            "seed": seed,
            "confidence": CONFIDENCE,
            "unit": CLUSTER_KEY,
        },
        "predictions": {
            "valid": sum(1 for r in results if not r.errors),
            "missing": sum(1 for r in results if r.errors == ["missing prediction file"]),
            "invalid": sum(
                1 for r in results if r.errors and r.errors != ["missing prediction file"]
            ),
            "extra_files_ignored": len(extra),
        },
        "overall": summarize(matrix, resamples=resamples, seed=seed, clusters=clusters),
        "breakdowns": breakdowns,
    }


def per_sheet_rows(results: Sequence[SheetResult]) -> list[dict[str, Any]]:
    return [
        {"sheet_id": r.sheet_id, **r.meta, "errors": r.errors[:5], "counts": r.counts}
        for r in results
    ]
