"""Command-line entry points (see `[project.scripts]` in pyproject.toml)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from drawing_extraction.evaluate import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    BenchmarkError,
    build_report,
    evaluate_sheets,
    load_benchmark,
    per_sheet_rows,
)
from drawing_extraction.schema import empty_record, ground_truth_errors


def _git_provenance() -> dict[str, Any]:
    here = Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(here), *args], capture_output=True, text=True, check=False
            )
        except OSError:
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(status)}


def evaluate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score predictions against a P1.0 benchmark.")
    parser.add_argument("--benchmark", type=Path, required=True, help="benchmark root directory")
    parser.add_argument(
        "--predictions", type=Path, required=True, help="directory of <sheet_id>.json"
    )
    parser.add_argument("--output", type=Path, required=True, help="metrics JSON to write")
    parser.add_argument("--per-sheet", type=Path, help="optional per-sheet JSONL to write")
    parser.add_argument("--split", help="evaluate only manifest rows with this split")
    parser.add_argument(
        "--group-by", nargs="*", help="manifest keys to break down by (default: all)"
    )
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    try:
        benchmark = load_benchmark(args.benchmark, split=args.split)
    except BenchmarkError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not benchmark.sheets:
        print("error: no sheets selected", file=sys.stderr)
        return 2

    results = evaluate_sheets(benchmark, args.predictions)
    provenance = {**_git_provenance(), "command": ["drawing-eval", *(argv or sys.argv[1:])]}
    report = build_report(
        benchmark,
        results,
        predictions=args.predictions,
        resamples=args.resamples,
        seed=args.seed,
        group_by=args.group_by,
        provenance=provenance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.per_sheet:
        lines = (json.dumps(row) for row in per_sheet_rows(results))
        args.per_sheet.write_text("\n".join(lines) + "\n")

    overall = report["overall"]["metrics"]
    print(f"sheets: {report['overall']['n_sheets']}  predictions: {report['predictions']}")
    for name in ("critical.f1", "tolerance_fit.f1", "absent_field_fpr", "schema_validity_rate"):
        value = overall[name]
        print(f"  {name:<22} {'n/a' if value is None else f'{value:.4f}'}")
    print(f"wrote {args.output}")
    return 0


def validate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check hand-written ground-truth records (schema + canonical spelling)."
    )
    parser.add_argument("records", type=Path, nargs="*", help="record JSON files")
    parser.add_argument("--template", action="store_true", help="print an empty record and exit")
    args = parser.parse_args(argv)

    if args.template:
        print(json.dumps(empty_record(), indent=2))
        return 0
    failed = 0
    for path in args.records:
        try:
            errors = ground_truth_errors(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError) as exc:
            errors = [str(exc)]
        failed += bool(errors)
        print(f"{'FAIL' if errors else 'ok  '} {path}")
        for error in errors:
            print(f"     {error}")
    return 1 if failed else 0


def reference_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write empty or oracle predictions for a benchmark."
    )
    parser.add_argument("kind", choices=["empty", "oracle"])
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="predictions directory")
    parser.add_argument("--split")
    args = parser.parse_args(argv)

    benchmark = load_benchmark(args.benchmark, split=args.split)
    args.output.mkdir(parents=True, exist_ok=True)
    for sheet in benchmark.sheets:
        record = sheet.record if args.kind == "oracle" else empty_record()
        (args.output / f"{sheet.sheet_id}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {len(benchmark.sheets)} {args.kind} predictions to {args.output}")
    return 0
