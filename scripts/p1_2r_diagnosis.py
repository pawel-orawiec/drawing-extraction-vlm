"""Spec P1.2r phase 1: where the real-drawing loss comes from, on the 20 real `dev` sheets.

Reads only the saved phase-1 runs (`artifacts/p1.2r/dev-real/<setup>/`) and the
ground truth of the human-only `dev` root, and writes
`artifacts/p1.2r/dev-real/diagnosis.{json,md}`. Never reads anything of `test`.

Usage: uv run python scripts/p1_2r_diagnosis.py [runs-dir]   (default artifacts/p1.2r/dev-real)
"""

from __future__ import annotations

import contextlib
import json
import re
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from drawing_extraction.evaluate import ITEM_KEYS, load_benchmark, load_prediction

BENCH = Path("build/benchmarks/p1.0-human-dev")
RUNS = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/p1.2r/dev-real")
SETUPS = (
    "teacher",
    "raw-2b",
    "student-2b",
    "raw-4b",
    "student-4b",
    "raw-9b",
    "cand-b",  # phase 3
    "cand-a",  # phase 3
)
STUDENTS = ("student-2b", "student-4b")
FIELDS = (
    "critical",
    "dimensions",
    "tolerance_fit",
    "gdt",
    "datums",
    "surface_finish",
    "bom",
)
N_EXAMPLES = 10


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _f1(tp: int, fp: int, fn: int) -> float | None:
    den = 2 * tp + fp + fn
    return None if den == 0 else 2 * tp / den


def _error_kind(message: str) -> str:
    """Group similar error messages: drop indices, numbers and quoted values."""
    text = re.sub(r"/\d+", "/#", message)
    text = re.sub(r"'[^']*'", "'…'", text)
    text = re.sub(r"\d+(\.\d+)?", "N", text)
    return text[:90]


def _nominal(d: dict[str, Any], strip: bool) -> tuple[Any, Any]:
    n = d.get("nominal") or ""
    if strip:
        with contextlib.suppress(InvalidOperation):
            n = str(Decimal(n).normalize())
    return d.get("kind"), n


def trailing_zero_probe(name: str) -> dict[str, Any]:
    """Diagnostic only, never a score: dimension F1 (kind + nominal) on the valid
    answers, as printed and with trailing zeros ignored ("96" vs "96.00")."""
    out: dict[str, Any] = {}
    rows = _jsonl(RUNS / name / "per_sheet.jsonl")
    for strip in (False, True):
        tp = fp = fn = 0
        for r in rows:
            if not r["counts"]["valid"]:
                continue
            pred = json.loads((RUNS / name / "predictions" / f"{r['sheet_id']}.json").read_text())
            gt = json.loads((BENCH / "records" / f"{r['sheet_id']}.json").read_text())
            a = Counter(_nominal(d, strip) for d in pred["dimensions"])
            b = Counter(_nominal(d, strip) for d in gt["dimensions"])
            t = sum((a & b).values())
            tp, fp, fn = tp + t, fp + sum(a.values()) - t, fn + sum(b.values()) - t
        out["ignoring_trailing_zeros" if strip else "as_printed"] = _f1(tp, fp, fn)
    return out


def setup_summary(name: str) -> dict[str, Any] | None:
    d = RUNS / name
    if not (d / "metrics.json").is_file():
        return None
    metrics = json.loads((d / "metrics.json").read_text())
    sheets = {r["sheet_id"]: r for r in _jsonl(d / "sheets.jsonl")}
    rows = _jsonl(d / "per_sheet.jsonl")
    valid = [r for r in rows if r["counts"]["valid"]]
    invalid = [r for r in rows if not r["counts"]["valid"]]
    kinds: Counter[str] = Counter()
    for r in invalid:
        s = sheets.get(r["sheet_id"], {})
        if s.get("truncated"):
            kinds["cut off at the token limit"] += 1
        elif s.get("parse_error"):
            kinds["unparseable: " + _error_kind(str(s["parse_error"]))] += 1
        else:
            kinds["schema: " + _error_kind(r["errors"][0] if r["errors"] else "?")] += 1

    def sums(subset: list[dict[str, Any]], field: str) -> dict[str, Any]:
        tp = sum(r["counts"][f"{field}.tp"] for r in subset)
        fp = sum(r["counts"][f"{field}.fp"] for r in subset)
        fn = sum(r["counts"][f"{field}.fn"] for r in subset)
        return {"tp": tp, "fp": fp, "fn": fn, "f1": _f1(tp, fp, fn)}

    by_text_layer: dict[str, Any] = {}
    for key, block in sorted(metrics.get("breakdowns", {}).get("text_layer", {}).items()):
        by_text_layer[key] = {
            "n_sheets": block.get("n_sheets"),
            "critical.f1": block["metrics"].get("critical.f1"),
            "schema_validity_rate": block["metrics"].get("schema_validity_rate"),
        }
    tokens = sorted(s.get("output_tokens") or 0 for s in sheets.values())
    title = {
        k.removeprefix("title_block.").removesuffix(".exact_match"): v
        for k, v in metrics["overall"]["metrics"].items()
        if k.startswith("title_block.")
    }
    return {
        "n_sheets": len(rows),
        "critical.f1": metrics["overall"]["metrics"]["critical.f1"],
        "critical.f1_ci95": metrics["overall"].get("ci95", {}).get("critical.f1"),
        "schema_validity_rate": metrics["overall"]["metrics"]["schema_validity_rate"],
        "absent_field_fpr": metrics["overall"]["metrics"]["absent_field_fpr"],
        "truncated": sum(1 for s in sheets.values() if s.get("truncated")),
        "output_tokens_median": tokens[len(tokens) // 2] if tokens else None,
        "invalid": len(invalid),
        "invalid_kinds": dict(kinds.most_common()),
        # Diagnostic only: an invalid answer scores as an empty record, so this
        # separates "could not answer in the format" from "read the drawing wrong".
        "critical_on_valid_only": sums(valid, "critical"),
        "critical_on_all": sums(rows, "critical"),
        "fields": {f: sums(rows, f) for f in FIELDS},
        "dimension_nominal_f1_valid": trailing_zero_probe(name),
        "title_block_exact_match": title,
        "by_text_layer": by_text_layer,
    }


def examples(name: str, limit: int) -> list[dict[str, Any]]:
    """Missed and extra items of valid answers (dimensions and GD&T), label next to prediction."""
    bench = load_benchmark(BENCH, split="dev")
    out: list[dict[str, Any]] = []
    for sheet in bench.sheets:
        pred, errors = load_prediction(RUNS / name / "predictions" / f"{sheet.sheet_id}.json")
        if errors:
            continue
        for field in ("dimensions", "gdt"):
            key = ITEM_KEYS[field]
            gt_items = {key(x): x for x in sheet.record[field]}
            pred_items = {key(x): x for x in pred[field]}
            missed = [v for k, v in gt_items.items() if k not in pred_items]
            extra = [v for k, v in pred_items.items() if k not in gt_items]
            for m in missed:
                # The closest wrong prediction: same nominal value, if any.
                near = [
                    e
                    for e in extra
                    if e.get("nominal", e.get("tolerance")) == m.get("nominal", m.get("tolerance"))
                ]
                out.append(
                    {
                        "sheet_id": sheet.sheet_id,
                        "field": field,
                        "label": m,
                        "prediction": near[0] if near else None,
                    }
                )
    # Critical items first (GD&T, toleranced dimensions), then one per sheet first.
    out.sort(key=lambda e: 0 if e["field"] == "gdt" or e["label"].get("tolerance") else 1)
    seen: set[str] = set()
    first: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for e in out:
        (rest if e["sheet_id"] in seen else first).append(e)
        seen.add(e["sheet_id"])
    return (first + rest)[:limit]


def fmt(v: Any, spec: str = ".3f") -> str:
    return "—" if v is None else format(v, spec)


def markdown(result: dict[str, Any]) -> str:
    s = result["setups"]
    lines = [
        "# Phase 1 diagnosis: the 20 real `dev` sheets (spec P1.2r)",
        "",
        f"Generated by `scripts/p1_2r_diagnosis.py` from `{RUNS}/`.",
        "20 sheets: intervals are wide; read this for patterns, not verdicts.",
        "",
        "## Scores",
        "",
        "| Setup | Critical F1 [95 % CI] | Valid answers | Cut off "
        "| Critical F1, valid answers only | Median output tokens |",
        "|---|---|---|---|---|---|",
    ]
    for name in SETUPS:
        r = s.get(name)
        if r is None:
            lines.append(f"| {name} | not run | | | | |")
            continue
        ci = r["critical.f1_ci95"] or {}
        lines.append(
            f"| {name} | {fmt(r['critical.f1'])} [{fmt(ci.get('low'))}, {fmt(ci.get('high'))}] "
            f"| {r['n_sheets'] - r['invalid']} / {r['n_sheets']} | {r['truncated']} "
            f"| {fmt(r['critical_on_valid_only']['f1'])} | {r['output_tokens_median']} |"
        )
    lines += [
        "",
        "## Trailing zeros (diagnostic, not a score)",
        "",
        "Dimension F1 by kind and nominal on each setup's valid answers, as printed "
        "and with trailing zeros ignored (`96` = `96.00`). The evaluator keeps them "
        "significant (spec P1.0, decision 3).",
        "",
        "| Setup | As printed | Trailing zeros ignored |",
        "|---|---|---|",
    ]
    for name in SETUPS:
        r = s.get(name)
        if r:
            z = r["dimension_nominal_f1_valid"]
            lines.append(
                f"| {name} | {fmt(z['as_printed'])} | {fmt(z['ignoring_trailing_zeros'])} |"
            )
    lines += ["", "## Invalid answers by kind", ""]
    for name in SETUPS:
        r = s.get(name)
        if r and r["invalid_kinds"]:
            lines.append(
                f"- **{name}**: " + "; ".join(f"{k} ({n})" for k, n in r["invalid_kinds"].items())
            )
    lines += ["", "## F1 per field (all 20 sheets)", ""]
    lines.append("| Field | " + " | ".join(n for n in SETUPS if s.get(n)) + " |")
    lines.append("|---" * (1 + sum(1 for n in SETUPS if s.get(n))) + "|")
    for field in FIELDS:
        cells = [
            f"{fmt(s[n]['fields'][field]['f1'])} ({s[n]['fields'][field]['tp']}/"
            f"{s[n]['fields'][field]['tp'] + s[n]['fields'][field]['fn']})"
            for n in SETUPS
            if s.get(n)
        ]
        lines.append(f"| {field} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Cells: F1 (items found / items labelled).",
        "",
        "## Title block, exact match",
        "",
    ]
    keys = sorted({k for n in SETUPS if s.get(n) for k in s[n]["title_block_exact_match"]})
    lines.append("| Field | " + " | ".join(n for n in SETUPS if s.get(n)) + " |")
    lines.append("|---" * (1 + sum(1 for n in SETUPS if s.get(n))) + "|")
    for k in keys:
        cells = [fmt(s[n]["title_block_exact_match"].get(k), ".2f") for n in SETUPS if s.get(n)]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += ["", "## With and without a text layer", ""]
    for name in SETUPS:
        r = s.get(name)
        if r:
            parts = [
                f"{k}: F1 {fmt(v['critical.f1'])}, valid {fmt(v['schema_validity_rate'], '.2f')} "
                f"(n = {v['n_sheets']})"
                for k, v in r["by_text_layer"].items()
            ]
            lines.append(f"- **{name}**: " + "; ".join(parts))
    for name in STUDENTS:
        ex = result["examples"].get(name, [])
        if not ex:
            continue
        lines += ["", f"## Examples: {name}, labelled items it missed", ""]
        for e in ex:
            pred = (
                "not found"
                if e["prediction"] is None
                else json.dumps(e["prediction"], sort_keys=True)
            )
            label = json.dumps(e["label"], sort_keys=True)
            shown = pred if e["prediction"] is None else f"`{pred}`"
            lines.append(f"- `{e['sheet_id']}` {e['field']}: label `{label}`; prediction {shown}")
    return "\n".join(lines) + "\n"


def main() -> None:
    result: dict[str, Any] = {
        "benchmark": str(BENCH),
        "setups": {n: setup_summary(n) for n in SETUPS},
        "examples": {
            n: examples(n, N_EXAMPLES) for n in STUDENTS if (RUNS / n / "metrics.json").is_file()
        },
    }
    (RUNS / "diagnosis.json").write_text(json.dumps(result, indent=1) + "\n")
    (RUNS / "diagnosis.md").write_text(markdown(result))
    print((RUNS / "diagnosis.md").read_text())


if __name__ == "__main__":
    main()
