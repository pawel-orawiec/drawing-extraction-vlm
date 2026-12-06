"""Command-line entry points (see `[project.scripts]` in pyproject.toml)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from drawing_extraction import SCHEMA_VERSION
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


def _gpu_platform() -> dict[str, Any]:
    """Platform flag from the GPU actually present (AGENTS.md hardware truth)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        gpus = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    except OSError:
        gpus = []
    on_3090 = platform.machine() == "x86_64" and any("RTX 3090" in g for g in gpus)
    return {"platform": "rtx3090_server" if on_3090 else "unknown", "gpus": gpus}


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


def _seed_range(text: str) -> range:
    low, sep, high = text.partition(":")
    if not sep:
        return range(int(low), int(low) + 1)
    return range(int(low), int(high))


def _levels(text: str) -> tuple[int, ...]:
    from drawing_extraction.synth.degrade import LEVELS

    try:
        levels = tuple(sorted({int(part) for part in text.split(",")}))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated levels, got {text!r}") from None
    if not levels or any(level != 0 and level not in LEVELS for level in levels):
        raise argparse.ArgumentTypeError(f"levels must be among 0, {sorted(LEVELS)}")
    return levels


def generate_main(argv: list[str] | None = None) -> int:
    from drawing_extraction.synth import GENERATOR_VERSION
    from drawing_extraction.synth.fonts import font_hashes
    from drawing_extraction.synth.generate import (
        TEMPLATES,
        GenerationError,
        check_seed,
        check_template,
        degrade_sheet,
        generate_sheet,
        library_versions,
        manifest_row,
        write_sheet,
    )
    from drawing_extraction.textlayer import check_pdf

    parser = argparse.ArgumentParser(
        description="Generate synthetic sheets into a benchmark root (spec P1.0a)."
    )
    parser.add_argument("--output", type=Path, required=True, help="benchmark root to create")
    parser.add_argument("--split", required=True, choices=["dev", "test", "train"])
    parser.add_argument("--seeds", type=_seed_range, required=True, help="LOW:HIGH (exclusive)")
    parser.add_argument("--template", default="iso_a3_v1", choices=sorted(TEMPLATES))
    parser.add_argument("--benchmark-version", default="unversioned")
    parser.add_argument("--no-png", action="store_true", help="skip rasterization")
    parser.add_argument(
        "--levels",
        type=_levels,
        default=(0,),
        help="degradation levels to write per seed, e.g. 0,3 (spec P1.0c)",
    )
    args = parser.parse_args(argv)

    if (args.output / "manifest.jsonl").exists():
        print(f"error: {args.output} already holds a benchmark", file=sys.stderr)
        return 2
    if args.no_png and args.levels != (0,):
        print("error: degraded levels need PNGs; drop --no-png", file=sys.stderr)
        return 2
    try:
        check_template(args.split, args.template)
        for seed in args.seeds:
            check_seed(args.split, seed)
    except GenerationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.output.mkdir(parents=True, exist_ok=True)
    info = {
        "benchmark_version": args.benchmark_version,
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        **_git_provenance(),
        # CPU-only work: record the host, not a GPU platform flag.
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "command": ["drawing-generate", *(argv if argv is not None else sys.argv[1:])],
        "libraries": library_versions(),
        "fonts": font_hashes(),
    }
    (args.output / "benchmark.json").write_text(json.dumps(info, indent=2) + "\n")
    failures = 0
    with (args.output / "manifest.jsonl").open("w") as manifest:
        for seed in args.seeds:
            sheet = generate_sheet(args.template, seed, png=not args.no_png)
            report = check_pdf(sheet.record, sheet.pdf)
            if not report.ok:  # a label that is not on the drawing fails the build
                failures += 1
                print(f"FAIL {sheet.sheet_id}", file=sys.stderr)
                for error in report.errors():
                    print(f"     {error}", file=sys.stderr)
                continue
            for level in args.levels:
                variant = degrade_sheet(sheet, level)
                write_sheet(args.output, variant)
                manifest.write(json.dumps(manifest_row(variant, args.split)) + "\n")
    written = (len(args.seeds) - failures) * len(args.levels)
    print(f"wrote {written} sheets to {args.output}; text-layer failures: {failures}")
    return 1 if failures else 0


def freeze_main(argv: list[str] | None = None) -> int:
    import os

    from drawing_extraction.synth.freeze import (
        BENCHMARK_VERSION,
        SET_VERSIONS,
        FreezeError,
        freeze,
        lock_bytes,
    )

    parser = argparse.ArgumentParser(
        description="Generate a frozen synthetic set and write its lock (specs P1.0d, P1.2a)."
    )
    parser.add_argument("--output", type=Path, required=True, help="lock file to write")
    parser.add_argument("--set", default=BENCHMARK_VERSION, choices=SET_VERSIONS)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    try:
        lock = freeze(args.jobs, args.set)
    except FreezeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(lock_bytes(lock))
    print(f"wrote {len(lock['sheets'])} sheet entries to {args.output}")
    return 0


def build_main(argv: list[str] | None = None) -> int:
    import os

    parser = argparse.ArgumentParser(
        description="Rebuild one frozen split from its lock, checking every hash (spec P1.0d)."
    )
    parser.add_argument(
        "--lock",
        type=Path,
        required=True,
        action="append",
        help="frozen lock; give it twice (synthetic, human) for one combined root",
    )
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--output", type=Path, required=True, help="benchmark root to create")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    if (args.output / "manifest.jsonl").exists():
        print(f"error: {args.output} already holds a benchmark", file=sys.stderr)
        return 2
    provenance = {
        **_git_provenance(),
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "command": ["drawing-build-benchmark", *(argv if argv is not None else sys.argv[1:])],
    }
    if len(args.lock) > 1:
        return _build_combined(args.lock, args.split, args.output, args.jobs, provenance)
    return _build_one(args.lock[0], args.split, args.output, args.jobs, provenance)


def _build_combined(
    locks: list[Path], split: str, output: Path, jobs: int, provenance: dict[str, Any]
) -> int:
    """Build each lock into `<output>/.parts/<n>`, then combine them into `output`."""
    import shutil

    from drawing_extraction.evaluate import BenchmarkError, combine_benchmarks

    parts = [output / ".parts" / str(n) for n in range(len(locks))]
    for lock, part in zip(locks, parts, strict=True):
        status = _build_one(lock, split, part, jobs, provenance)
        if status:
            return status
    versions = [json.loads((p / "benchmark.json").read_text())["benchmark_version"] for p in parts]
    info = {
        "benchmark_version": "+".join(versions),
        "locks": {str(lock): hashlib.sha256(lock.read_bytes()).hexdigest() for lock in locks},
        "provenance": provenance,
    }
    try:
        n = combine_benchmarks(parts, output, info)
    except BenchmarkError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    shutil.rmtree(output / ".parts")
    print(f"combined {split}: {n} sheets from {' + '.join(versions)} into {output}")
    return 0


def _build_one(lock: Path, split: str, output: Path, jobs: int, provenance: dict[str, Any]) -> int:
    from drawing_extraction.synth.freeze import FreezeError, build

    if json.loads(lock.read_text()).get("benchmark_version", "").startswith("p1.0-human"):
        return _build_human(lock, split, output, provenance)
    try:
        mismatches = build(lock, split, output, jobs, provenance)
    except FreezeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for line in mismatches[:20]:
        print(f"MISMATCH {line}", file=sys.stderr)
    if mismatches:
        print(f"error: {len(mismatches)} hash mismatches; no manifest written", file=sys.stderr)
        return 1
    print(f"built {split} into {output}; every hash matches the lock")
    return 0


def _build_human(lock_path: Path, split: str, output: Path, provenance: dict[str, Any]) -> int:
    import hashlib

    from drawing_extraction import human

    raw = lock_path.read_bytes()
    lock = json.loads(raw)
    try:
        source = human.load_source()
        problems = human.render_split(lock, split, output, source, need_records=True)
    except human.HumanSliceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for line in problems[:20]:
        print(f"MISMATCH {line}", file=sys.stderr)
    if problems:
        print(f"error: {len(problems)} problems; no manifest written", file=sys.stderr)
        return 1
    info = {
        "benchmark_version": lock["benchmark_version"],
        "split": split,
        "schema_version": SCHEMA_VERSION,
        "source": lock["source"],
        "lock_sha256": hashlib.sha256(raw).hexdigest(),
        "libraries": lock["libraries"],
        **provenance,
    }
    human.write_manifest(lock, split, output, info)
    print(f"built human {split} into {output}; every hash matches the lock")
    return 0


def human_slice_main(argv: list[str] | None = None) -> int:
    from drawing_extraction import human

    parser = argparse.ArgumentParser(
        description="Human-drafted slice from openly licensed drawings (spec P1.0f)."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="download the source PDF and check its hash")
    fetch.add_argument("--dest", type=Path, default=human.DEFAULT_SOURCE_PATH)
    lock = sub.add_parser("lock", help="screening + seeded split + hashes -> lock")
    lock.add_argument("--source", type=Path, default=human.DEFAULT_SOURCE_PATH)
    lock.add_argument("--output", type=Path, default=human.LOCK_FILE)
    render = sub.add_parser("render", help="render one split's sheets (no records needed)")
    render.add_argument("--lock", type=Path, default=human.LOCK_FILE)
    render.add_argument("--source", type=Path, default=human.DEFAULT_SOURCE_PATH)
    render.add_argument("--split", required=True, choices=["dev", "test"])
    render.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            path = human.fetch(args.dest)
            print(f"{path}: sha256 {human.SOURCE['sha256']} ok")
        elif args.command == "lock":
            lock_data = human.make_lock(human.load_source(args.source))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(human.lock_bytes(lock_data))
            counts = {s: sum(e["split"] == s for e in lock_data["sheets"]) for s in ("dev", "test")}
            labelled = sum(e["sha256"]["record"] is not None for e in lock_data["sheets"])
            print(
                f"wrote {args.output}: dev {counts['dev']}, test {counts['test']}, "
                f"reserve {len(lock_data['reserve'])}, excluded {len(lock_data['excluded'])}, "
                f"owner check {len(lock_data['owner_check_pages']['first'])}"
                f"+{len(lock_data['owner_check_pages']['extension'])}, labelled {labelled}"
            )
        else:
            lock_data = json.loads(args.lock.read_text())
            problems = human.render_split(
                lock_data,
                args.split,
                args.output,
                human.load_source(args.source),
                need_records=False,
            )
            for line in problems:
                print(f"MISMATCH {line}", file=sys.stderr)
            if problems:
                return 1
            print(f"rendered {args.split} into {args.output}; every PNG hash matches the lock")
    except human.HumanSliceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def textlayer_main(argv: list[str] | None = None) -> int:
    from drawing_extraction.textlayer import check_pdf

    parser = argparse.ArgumentParser(
        description="Check that every labelled string is printed in each sheet's PDF text layer."
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument(
        "--cross-check",
        action="store_true",
        help="also report pdfium page text and pdftotext results (informational)",
    )
    parser.add_argument("--output", type=Path, help="optional JSON report")
    args = parser.parse_args(argv)

    methods = ["objects", "page", "pdftotext"] if args.cross_check else ["objects"]
    rows = [
        json.loads(line)
        for line in (args.benchmark / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    results: dict[str, dict[str, list[str]]] = {}
    passed = dict.fromkeys(methods, 0)
    checked = 0
    for row in rows:
        pdf_path = args.benchmark / "sheets" / row["sheet_id"] / "sheet.pdf"
        if not pdf_path.is_file():
            continue
        checked += 1
        record = json.loads((args.benchmark / "records" / f"{row['sheet_id']}.json").read_text())
        pdf = pdf_path.read_bytes()
        for method in methods:
            report = check_pdf(record, pdf, method)
            passed[method] += report.ok
            if not report.ok:
                results.setdefault(row["sheet_id"], {})[method] = report.errors()
    for sheet_id, by_method in results.items():
        for error in by_method.get("objects", []):
            print(f"FAIL {sheet_id}: {error}")
    for method in methods:
        role = "gate" if method == "objects" else "cross-check"
        print(f"{method:<10} ({role}): {passed[method]}/{checked} sheets pass")
    if args.output:
        report_json = {
            **_git_provenance(),
            "command": ["drawing-textlayer-check", *(argv if argv is not None else sys.argv[1:])],
            "benchmark": str(args.benchmark),
            "checked": checked,
            "passed": passed,
            "failures": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report_json, indent=2, ensure_ascii=False) + "\n")
    return 0 if checked and passed["objects"] == checked else 1


def spot_check_main(argv: list[str] | None = None) -> int:
    import os

    from drawing_extraction.synth.freeze import FreezeError
    from drawing_extraction.synth.spotcheck import prepare, summary, verify

    parser = argparse.ArgumentParser(
        description="Prepare or verify the human spot-check of the frozen benchmark (spec P1.0e)."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare", help="regenerate the sample and write review.html")
    prep.add_argument("--lock", type=Path, required=True)
    prep.add_argument("--output", type=Path, default=Path("build/spot-check"))
    prep.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ver = sub.add_parser("verify", help="check a results file downloaded from review.html")
    ver.add_argument("--lock", type=Path, required=True)
    ver.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            mismatches = prepare(args.lock, args.output, args.jobs)
            for line in mismatches[:20]:
                print(f"MISMATCH {line}", file=sys.stderr)
            if mismatches:
                print(f"error: {len(mismatches)} hash mismatches; no page written", file=sys.stderr)
                return 1
            print(f"open {(args.output / 'review.html').resolve()} in a browser")
            return 0
        results = json.loads(args.results.read_text())
        problems = verify(args.lock, results)
    except FreezeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for problem in problems:
        print(f"PROBLEM {problem}")
    counts = summary(results)
    print(
        f"{counts['sheets']} sheets: {counts['passed']} passed, {counts['flagged']} flagged; "
        f"{len(problems)} problems"
    )
    return 1 if problems else 0


def predict_main(argv: list[str] | None = None) -> int:
    from drawing_extraction.baseline.backends import (
        Backend,
        BackendError,
        OllamaBackend,
        TransformersBackend,
    )
    from drawing_extraction.baseline.run import RunConfig, RunError, run

    parser = argparse.ArgumentParser(
        description="Run one model configuration over a benchmark split (spec P1.1)."
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--backend", required=True, choices=["ollama", "transformers"])
    parser.add_argument("--model", required=True, help="e.g. qwen3.8:27b or Qwen/Qwen3.5-9B")
    parser.add_argument("--revision", help="Hugging Face revision (transformers backend)")
    parser.add_argument("--long-side", type=int, required=True, help="input long side in px")
    parser.add_argument("--output", type=Path, required=True, help="run directory")
    parser.add_argument("--prompt", default="extract-v3")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--limit", type=int, help="first N sheets only (smoke tests)")
    parser.add_argument("--adapter", type=Path, help="PEFT LoRA directory (transformers backend)")
    parser.add_argument(
        "--merge-adapter", action="store_true", help="merge the LoRA into the weights first"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="required for --split test; only for configurations frozen in the decision log",
    )
    args = parser.parse_args(argv)
    backend: Backend
    if args.adapter is not None and args.backend != "transformers":
        print("error: --adapter needs --backend transformers", file=sys.stderr)
        return 2
    if args.merge_adapter and args.adapter is None:
        print("error: --merge-adapter needs --adapter", file=sys.stderr)
        return 2
    if args.backend == "ollama":
        backend = OllamaBackend(
            args.model, max_new_tokens=args.max_new_tokens, num_ctx=args.num_ctx
        )
    else:
        backend = TransformersBackend(
            args.model,
            revision=args.revision,
            max_new_tokens=args.max_new_tokens,
            adapter=args.adapter,
            merge_adapter=args.merge_adapter,
        )
    config = RunConfig(
        benchmark=args.benchmark,
        split=args.split,
        long_side=args.long_side,
        output=args.output,
        prompt=args.prompt,
        limit=args.limit,
        allow_test=args.allow_test,
        resume=args.resume,
    )
    provenance = {
        **_git_provenance(),
        **_gpu_platform(),
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "command": ["drawing-predict", *(argv if argv is not None else sys.argv[1:])],
    }
    try:
        counts = run(config, backend, provenance, progress=print)
    except (RunError, BackendError, BenchmarkError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"done: {counts['ok']} parsed, {counts['invalid']} unparseable, "
        f"{counts['error']} failed, {counts['skipped']} already done"
    )
    print(
        f"score with: drawing-eval --benchmark {args.benchmark} --split {args.split} "
        f"--predictions {args.output / 'predictions'} --output {args.output / 'metrics.json'}"
    )
    return 0


def latency_main(argv: list[str] | None = None) -> int:
    from drawing_extraction.baseline.backends import BackendError, TransformersBackend
    from drawing_extraction.baseline.latency import (
        MIN_TIMED,
        MIN_WARMUP,
        LatencyConfig,
        LatencyError,
        measure,
    )

    parser = argparse.ArgumentParser(
        description="Latency of one student configuration on dev (AGENTS.md rule 1, spec P1.1)."
    )
    parser.add_argument("--benchmark", type=Path, required=True, help="built dev benchmark")
    parser.add_argument("--model", required=True, help="e.g. Qwen/Qwen3.5-9B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--long-side", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write")
    parser.add_argument("--prompt", default="extract-v3")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=MIN_WARMUP)
    parser.add_argument("--timed", type=int, default=MIN_TIMED)
    parser.add_argument("--adapter", type=Path, help="PEFT LoRA directory")
    parser.add_argument(
        "--merge-adapter", action="store_true", help="merge the LoRA into the weights first"
    )
    args = parser.parse_args(argv)
    if args.merge_adapter and args.adapter is None:
        print("error: --merge-adapter needs --adapter", file=sys.stderr)
        return 2
    backend = TransformersBackend(
        args.model,
        revision=args.revision,
        max_new_tokens=args.max_new_tokens,
        adapter=args.adapter,
        merge_adapter=args.merge_adapter,
    )
    config = LatencyConfig(
        benchmark=args.benchmark,
        long_side=args.long_side,
        output=args.output,
        prompt=args.prompt,
        warmup=args.warmup,
        timed=args.timed,
    )
    provenance = {
        **_git_provenance(),
        **_gpu_platform(),
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "command": ["drawing-latency", *(argv if argv is not None else sys.argv[1:])],
    }
    try:
        result = measure(config, backend, provenance, progress=print)
    except (LatencyError, BackendError, BenchmarkError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    s = result["summary"]["seconds_per_sheet"]
    print(f"seconds per sheet: p50 {s['p50']:.2f}  p95 {s['p95']:.2f}  p99 {s['p99']:.2f}")
    return 0


def save_checkpoint_main(argv: list[str] | None = None) -> int:
    from drawing_extraction.baseline.backends import BackendError
    from drawing_extraction.engine.checkpoint import save_merged_checkpoint

    parser = argparse.ArgumentParser(
        description="Merge a LoRA into its base and save a verified checkpoint (spec P1.3)."
    )
    parser.add_argument("--model", required=True, help="e.g. Qwen/Qwen3.5-2B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--adapter", type=Path, required=True, help="PEFT LoRA directory")
    parser.add_argument("--output", type=Path, required=True, help="new checkpoint directory")
    args = parser.parse_args(argv)
    provenance = {
        **_git_provenance(),
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "command": ["drawing-save-checkpoint", *(argv if argv is not None else sys.argv[1:])],
    }
    try:
        card = save_merged_checkpoint(
            args.model, args.revision, args.adapter, args.output, provenance
        )
    except BackendError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"saved {args.output}: {card['tensors']} tensors verified, "
        f"{len(card['files_sha256'])} files"
    )
    return 0


def serve_bench_main(argv: list[str] | None = None) -> int:
    import os

    from drawing_extraction.baseline.backends import BackendError, TransformersBackend
    from drawing_extraction.engine.serve_bench import (
        BenchConfig,
        Engine,
        ServeBenchError,
        TorchBatchEngine,
        TraceWindow,
        VllmEngine,
        run_bench,
    )

    parser = argparse.ArgumentParser(
        description="Closed-loop serving benchmark, speed + memory + answers (spec P1.3)."
    )
    parser.add_argument("--engine", choices=["torch", "vllm"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint served")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--long-side", type=int, default=2560)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new result directory")
    parser.add_argument("--prompt", default="extract-v3")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--warmup", type=int, help="default max(20, 2C)")
    parser.add_argument("--timed", type=int, help="default max(200, 10C)")
    parser.add_argument("--max-batch", type=int, help="torch: largest batch (default C)")
    parser.add_argument("--url", default="http://127.0.0.1:8013", help="vllm server")
    parser.add_argument("--server-info", type=Path, help="vllm: server.json from p1_3_serve.sh")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument(
        "--allow-truncated",
        action="store_true",
        help="keep and score cut-off answers instead of aborting (spec P1.3, test accuracy runs)",
    )
    parser.add_argument("--trace-after", type=int, help="P2.1: start the trace after N timed")
    parser.add_argument("--trace-requests", type=int, help="P2.1: stop it after M more")
    parser.add_argument("--trace-start", help="P2.1: command run at the window start")
    parser.add_argument("--trace-stop", help="P2.1: command run at the window end")
    args = parser.parse_args(argv)
    trace_args = (args.trace_after, args.trace_requests, args.trace_start, args.trace_stop)
    if any(a is not None for a in trace_args) and None in trace_args:
        print("error: the four --trace-* options go together", file=sys.stderr)
        return 2

    card_path = args.checkpoint / "checkpoint.json"
    checkpoint = json.loads(card_path.read_text()) if card_path.is_file() else None
    if checkpoint is None:
        print(f"error: {card_path} missing (checkpoint identity)", file=sys.stderr)
        return 2
    engine: Engine
    if args.engine == "torch":
        backend = TransformersBackend(str(args.checkpoint), max_new_tokens=args.max_new_tokens)
        engine = TorchBatchEngine(backend, max_batch=args.max_batch or args.concurrency)
        vram_pid = os.getpid()
    else:
        if args.server_info is None:
            print("error: --engine vllm needs --server-info", file=sys.stderr)
            return 2
        info = json.loads(args.server_info.read_text())
        if Path(info["checkpoint"]).resolve() != args.checkpoint.resolve():
            print("error: the server serves another checkpoint", file=sys.stderr)
            return 2
        if int(info["max_num_seqs"]) != args.concurrency:
            print("error: server max_num_seqs differs from --concurrency", file=sys.stderr)
            return 2
        engine = VllmEngine(args.url, max_tokens=args.max_new_tokens, server_info=info)
        vram_pid = int(info["pid"])
    config = BenchConfig(
        benchmark=args.benchmark,
        split=args.split,
        long_side=args.long_side,
        concurrency=args.concurrency,
        output=args.output,
        prompt=args.prompt,
        warmup=args.warmup,
        timed=args.timed,
        allow_test=args.allow_test,
        allow_truncated=args.allow_truncated,
        trace=None
        if args.trace_after is None
        else TraceWindow(
            args.trace_after,
            args.trace_requests,
            shlex.split(args.trace_start),
            shlex.split(args.trace_stop),
        ),
    )
    provenance = {
        **_git_provenance(),
        **_gpu_platform(),
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "checkpoint": {
            "path": str(args.checkpoint),
            "card": checkpoint,
        },
        "command": ["drawing-serve-bench", *(argv if argv is not None else sys.argv[1:])],
    }
    try:
        header = run_bench(config, engine, vram_pid, provenance, progress=print)
    except (ServeBenchError, BackendError, BenchmarkError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    s = header["summary"]
    r = s["seconds_per_request"]
    print(
        f"C={args.concurrency}: {s['documents_per_second']:.3f} documents/s, "
        f"p50 {r['p50']:.2f} s, p99 {r['p99']:.2f} s, peak {s['peak_vram_mib']} MiB"
    )
    return 0


def prep_bench_main(argv: list[str] | None = None) -> int:
    from drawing_extraction.engine.prep_backends import GpuPrep, TorchPrep, VllmPrep
    from drawing_extraction.engine.prep_bench import (
        PrepBackend,
        PrepBenchError,
        PrepConfig,
        run_prep_bench,
    )

    parser = argparse.ArgumentParser(
        description="Offline timing of the image stages S0-S3 (spec P2.1, Method 3)."
    )
    parser.add_argument(
        "--engine",
        choices=["vllm", "torch", "gpu"],
        required=True,
        help="vllm, gpu: run with the vLLM env Python (scripts/p2_1_prep_bench.sh)",
    )
    parser.add_argument("--threads", type=int, default=16, help="gpu: PNG decode threads")
    parser.add_argument(
        "--dtype",
        choices=["uint8", "bfloat16", "float32"],
        default="bfloat16",
        help="gpu: kernel output (uint8 = served pixel_values; else normalized as vLLM does)",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new result directory")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--long-side", type=int, default=2560)
    parser.add_argument("--prompt", default="extract-v3")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--timed", type=int, default=200)
    parser.add_argument(
        "--expect-prompt-tokens", type=int, default=5552, help="0 disables the check"
    )
    args = parser.parse_args(argv)

    backend: PrepBackend
    if args.engine == "vllm":
        backend = VllmPrep(args.checkpoint)
    elif args.engine == "gpu":
        backend = GpuPrep(args.checkpoint, threads=args.threads, dtype=args.dtype)
    else:
        backend = TorchPrep(args.checkpoint)
    config = PrepConfig(
        benchmark=args.benchmark,
        output=args.output,
        batch=args.batch,
        long_side=args.long_side,
        prompt=args.prompt,
        warmup=args.warmup,
        timed=args.timed,
        expect_prompt_tokens=args.expect_prompt_tokens or None,
    )
    provenance = {
        **_git_provenance(),
        **_gpu_platform(),
        "host": {
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu": _cpu_model(),
            "cpus": os.cpu_count(),
        },
        "command": ["drawing-prep-bench", *(argv if argv is not None else sys.argv[1:])],
    }
    try:
        header = run_prep_bench(config, backend, provenance, progress=print)
    except (PrepBenchError, BenchmarkError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    s = header["summary"]
    parts = ", ".join(f"{k} {v['p50'] * 1000:.1f}" for k, v in s["stages"].items())
    print(
        f"B={args.batch}: p50 ms per iteration {s['seconds_per_iteration']['p50'] * 1000:.1f} "
        f"({parts}); S1-S3 p50 {s['baseline_s1_s3']['p50'] * 1000:.1f} ms; "
        f"cache hits {s['cache_hits']}"
    )
    return 0


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def parity_main(argv: list[str] | None = None) -> int:
    from drawing_extraction.baseline import load_prompt
    from drawing_extraction.baseline.backends import TransformersBackend
    from drawing_extraction.baseline.image import resize_long_side
    from drawing_extraction.engine import parity

    parser = argparse.ArgumentParser(
        description="Top-20 log-probabilities of the first answer token (rule 2, spec P1.3)."
    )
    parser.add_argument("--engine", choices=["torch", "vllm", "compare"], required=True)
    parser.add_argument("--checkpoint", type=Path, help="torch: checkpoint directory")
    parser.add_argument("--url", default="http://127.0.0.1:8013", help="vllm server")
    parser.add_argument("--benchmark", type=Path, default=Path("build/benchmarks/p1.0-dev"))
    parser.add_argument("--sheets", type=int, default=50)
    parser.add_argument("--long-side", type=int, default=2560)
    parser.add_argument("--reference", type=Path, help="compare: torch JSON")
    parser.add_argument("--other", type=Path, help="compare: engine JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        print(f"error: {args.output} exists", file=sys.stderr)
        return 2
    provenance = {
        **_git_provenance(),
        **_gpu_platform(),
        "command": ["drawing-parity", *(argv if argv is not None else sys.argv[1:])],
    }
    if args.engine == "compare":
        if args.reference is None or args.other is None:
            print("error: compare needs --reference and --other", file=sys.stderr)
            return 2
        ref = json.loads(args.reference.read_text())
        other = json.loads(args.other.read_text())
        result = {
            "reference": str(args.reference),
            "other": str(args.other),
            **parity.compare(ref["top_logprobs"], other["top_logprobs"]),
            **provenance,
        }
        args.output.write_text(json.dumps(result, indent=1) + "\n")
        print(
            f"max abs error {result['max_abs_error']}, top-1 agreement "
            f"{result['top1_agreement']}, missing tokens {result['missing_tokens']}"
        )
        return 0
    prompt = load_prompt("extract-v3")
    sheet_ids = [s.sheet_id for s in load_benchmark(args.benchmark, split="dev").sheets]
    chosen = parity.first_sheets(sheet_ids, args.sheets)
    backend = None
    if args.engine == "torch":
        if args.checkpoint is None:
            print("error: torch needs --checkpoint", file=sys.stderr)
            return 2
        backend = TransformersBackend(str(args.checkpoint))
    tops = {}
    for sid in chosen:
        png = resize_long_side(
            (args.benchmark / "sheets" / sid / "sheet.png").read_bytes(), args.long_side
        )
        if backend is not None:
            tops[sid] = parity.top_logprobs_torch(backend, png, prompt)
        else:
            tops[sid] = parity.top_logprobs_vllm(args.url, png, prompt)
    result = {
        "engine": args.engine,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "url": args.url if args.engine == "vllm" else None,
        "benchmark": str(args.benchmark),
        "long_side_px": args.long_side,
        "top": parity.TOP,
        "top_logprobs": tops,
        **provenance,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote top-{parity.TOP} log-probabilities for {len(tops)} sheets")
    return 0


def train_data_main(argv: list[str] | None = None) -> int:
    import os

    from drawing_extraction.train.data import FIRST_TRAIN_SEED, DataConfig, DataError, build

    parser = argparse.ArgumentParser(
        description="Build P1.2 training data from the generator, with the contamination guard."
    )
    parser.add_argument("--output", type=Path, required=True, help="dataset directory to create")
    parser.add_argument("--lock", type=Path, required=True, help="frozen benchmark lock to guard")
    parser.add_argument("--drawings", type=int, required=True, help="train drawings (x2 sheets)")
    parser.add_argument("--val-drawings", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=FIRST_TRAIN_SEED)
    parser.add_argument("--prompt", default="extract-v3")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--extra-template", help="train-only template mixed into train (spec P1.2r)"
    )
    parser.add_argument("--extra-drawings", type=int, default=0)
    args = parser.parse_args(argv)
    config = DataConfig(
        output=args.output,
        lock=args.lock,
        drawings=args.drawings,
        val_drawings=args.val_drawings,
        first_seed=args.first_seed,
        prompt=args.prompt,
        jobs=args.jobs,
        extra_template=args.extra_template,
        extra_drawings=args.extra_drawings,
    )
    provenance = {
        **_git_provenance(),
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "command": ["drawing-train-data", *(argv if argv is not None else sys.argv[1:])],
    }
    try:
        card = build(config, provenance)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"wrote {card['sheets']} sheets to {args.output}; "
        f"failed drawings: {len(card['failed_drawings'])}; contamination guard passed"
    )
    return 0


def train_main(argv: list[str] | None = None) -> int:
    from drawing_extraction.train.lora import TrainConfig, TrainError, train

    parser = argparse.ArgumentParser(description="16-bit LoRA training of the student (spec P1.2).")
    parser.add_argument("--dataset", type=Path, required=True, help="drawing-train-data output")
    parser.add_argument("--output", type=Path, required=True, help="run directory to create")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--long-side", type=int, default=2560)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, help="cap optimizer steps (memory probe)")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-limit", type=int, default=50)
    parser.add_argument("--vision-lora", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    config = TrainConfig(
        dataset=args.dataset,
        output=args.output,
        model_id=args.model,
        revision=args.revision,
        long_side=args.long_side,
        rank=args.rank,
        alpha=args.alpha,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        val_limit=args.val_limit,
        vision_lora=args.vision_lora,
        seed=args.seed,
    )
    provenance = {
        **_git_provenance(),
        **_gpu_platform(),
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "command": ["drawing-train", *(argv if argv is not None else sys.argv[1:])],
    }
    try:
        result = train(config, provenance, progress=print)
    except TrainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"done: {json.dumps(result)}")
    return 0


def mechatlas_main(argv: list[str] | None = None) -> int:
    from drawing_extraction import mechatlas as m

    parser = argparse.ArgumentParser(
        description="Second real dev source, MechAtlas (spec P1.2r phase 2); dev only."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sample", help="list the pinned revision, write the seeded sample")
    fetch = sub.add_parser("fetch", help="download the sampled PDFs (owner's HF login)")
    fetch.add_argument("--limit", type=int, default=m.SAMPLE_SIZE)
    sub.add_parser("screen", help="page-1 images and text-layer flags for the screener")
    parser.add_argument("--data-dir", type=Path, default=m.DATA_DIR)
    parser.add_argument("--source-dir", type=Path, default=m.SOURCE_DIR)
    parser.add_argument("--screen-dir", type=Path, default=m.SCREEN_DIR)
    args = parser.parse_args(argv)
    sample_file = args.data_dir / "sample.json"
    try:
        if args.command == "sample":
            listing = m.list_remote()
            paths = m.sample(listing)
            doc = m.sample_document(paths, len(m.drawing_paths(listing)))
            args.data_dir.mkdir(parents=True, exist_ok=True)
            sample_file.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
            print(f"wrote {sample_file}: {len(paths)} of {doc['pool_size']} drawings")
            return 0
        paths = [e["path"] for e in json.loads(sample_file.read_text())["sample"]]
        if args.command == "fetch":
            rows = m.fetch(paths[: args.limit], args.source_dir)
            (args.data_dir / "downloads.jsonl").write_text(m.jsonl(rows))
            total = sum(r["bytes"] for r in rows)
            print(f"fetched {len(rows)} PDFs ({total / 1e6:.1f} MB) to {args.source_dir}")
        else:
            rows = m.screen(paths, args.source_dir, args.screen_dir)
            (args.screen_dir / "facts.jsonl").write_text(m.jsonl(rows))
            flagged = sum(bool(r["flags"]) for r in rows)
            print(f"screen facts for {len(rows)} sheets in {args.screen_dir}; {flagged} flagged")
    except m.MechAtlasError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def human_label_main(argv: list[str] | None = None) -> int:
    """Two-labeller workflow for the human slice (spec P1.0f, "Labelling method")."""
    from drawing_extraction import human, human_label

    parser = argparse.ArgumentParser(description=human_label_main.__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    images = sub.add_parser("images", help="overview + full-resolution tiles of rendered sheets")
    images.add_argument("--sheets", type=Path, required=True, help="render output (.../sheets)")
    images.add_argument("--output", type=Path, required=True)
    for name, text in (("claude", "wrap label A"), ("gpt", "run label B through codex exec")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--sheet", required=True)
        p.add_argument("--images", type=Path, required=True, help="images dir of the sheet")
        if name == "claude":
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--answer", type=Path, help="label written in a session")
            source.add_argument("--headless", action="store_true", help="run claude -p")
            p.add_argument("--force", action="store_true", help="replace an existing label A")
        else:
            p.add_argument("--model", default=human_label.GPT_MODEL)
            p.add_argument("--effort", default=human_label.GPT_EFFORT)
            p.add_argument("--force", action="store_true", help="replace an existing label B")
    compare = sub.add_parser("compare", help="compare labels A and B; text-layer check")
    compare.add_argument("--sheets", type=Path, required=True, help="render output (.../sheets)")
    compare.add_argument("--output", type=Path, required=True)
    final = sub.add_parser("finalize", help="final records: agreed items + owner decisions")
    final.add_argument("--compare", type=Path, required=True, help="output of compare")
    hint = sub.add_parser("hint", help="Neon's reading of each owner question (a hint)")
    hint.add_argument("--compare", type=Path, required=True, help="output of compare")
    hint.add_argument("--images", type=Path, required=True, help="root of per-sheet images")
    hint.add_argument("--sheet", action="append", help="only these sheets (repeatable)")
    check = sub.add_parser("check", help="model sample check of one final record")
    check.add_argument("--sheet", required=True)
    check.add_argument("--images", type=Path, required=True, help="images dir of the sheet")
    check.add_argument("--checker", choices=sorted(human_label.CHECKERS), required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "images":
            for sheet_dir in sorted(p for p in args.sheets.iterdir() if p.is_dir()):
                hashes = human_label.write_sheet_images(
                    (sheet_dir / "sheet.png").read_bytes(), args.output / sheet_dir.name
                )
                print(f"{sheet_dir.name}: {len(hashes)} images")
            return 0
        if args.command == "finalize":
            adjudications = human_label.read_adjudications()
            for path in sorted(args.compare.glob("*.json")):
                result = json.loads(path.read_text())
                record = human_label.final_record(result, adjudications)
                sheet_id = result["sheet_id"]
                for directory, body in (
                    (human_label.RECORDS_DIR, record),
                    (human_label.UNSCORED_DIR, result["unscored"]),
                ):
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / f"{sheet_id}.json").write_text(
                        json.dumps(body, indent=1, ensure_ascii=False) + "\n"
                    )
                print(f"{sheet_id}: final record written")
            return 0
        instructions = human_label.INSTRUCTIONS_FILE.read_text()
        if args.command == "hint":
            quirks = {
                (r["sheet_id"], r["miss"])
                for r in map(json.loads, human_label.TEXTLAYER_RESOLUTIONS.read_text().splitlines())
                if r["resolution"] == "text-layer quirk"
            }
            for path in sorted(args.compare.glob("*.json")):
                result = json.loads(path.read_text())
                sheet_id = result["sheet_id"]
                if args.sheet and sheet_id not in args.sheet:
                    continue
                misses = [m for m in result["textlayer"] or [] if (sheet_id, m) not in quirks]
                questions = human_label.review_questions(result, misses)
                target = human_label.HINTS_DIR / f"{sheet_id}.json"
                if not questions or target.exists():
                    continue
                prompt = human_label.hint_prompt(questions, instructions)
                text, run = human_label.run_checker(
                    human_label.HINT_CHECKER, args.images / sheet_id, prompt
                )
                body = {"sheet_id": sheet_id, "questions": questions, "run": run, "raw": text}
                body["hints"] = human_label.parse_hints(text, [q["id"] for q in questions])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")
                print(f"{sheet_id}: {len(questions)} hints")
            return 0
        if args.command == "check":
            record_file = human_label.RECORDS_DIR / f"{args.sheet}.json"
            record = json.loads(record_file.read_text())
            unscored = json.loads((human_label.UNSCORED_DIR / f"{args.sheet}.json").read_text())
            lines = human_label.check_lines(record)
            prompt = human_label.check_prompt(lines, unscored["claude"], instructions)
            text, run = human_label.run_checker(args.checker, args.images, prompt)
            target = human_label.CHECKS_DIR / args.checker / f"{args.sheet}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            body = {
                "sheet_id": args.sheet,
                "checker": args.checker,
                "record_sha256": human.sha256(record_file.read_bytes()),
                "prompt_sha256": human.sha256(prompt.encode()),
                "images": {
                    p.name: human.sha256(p.read_bytes()) for p in sorted(args.images.glob("*.png"))
                },
                "run": run,
                "lines": lines,
                "raw": text,
            }
            try:
                body["answer"] = human_label.parse_check(text, len(lines))
            finally:
                target.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")
            bad = [i for i in body["answer"]["items"] if i["verdict"] != "correct"]
            print(
                f"{args.sheet} {args.checker}: {len(bad)} not correct, "
                f"{len(body['answer']['missing'])} missing"
            )
            return 0
        meta = {"instructions_sha256": human.sha256(instructions.encode())}
        if args.command in ("claude", "gpt"):
            hashes = {
                p.name: human.sha256(p.read_bytes()) for p in sorted(args.images.glob("*.png"))
            }
            target = human_label.label_path(args.command, args.sheet)
            if args.command == "claude":
                if target.exists() and not args.force:
                    raise human.HumanSliceError(f"{target} exists; --force to replace")
                model = human_label.CLAUDE_MODEL
                if args.headless:
                    answer, run = human_label.run_claude_label(args.images, instructions)
                else:
                    answer = human_label.parse_answer(args.answer.read_text())
                    run = {"source": "written in a Claude Code session"}
            else:
                if not human_label.label_path("claude", args.sheet).exists():
                    raise human.HumanSliceError("label A must be written before label B runs")
                if target.exists() and not args.force:
                    raise human.HumanSliceError(f"{target} exists; --force to replace")
                answer, run = human_label.run_gpt(
                    args.images, instructions, model=args.model, effort=args.effort
                )
                model = args.model
            label = human_label.label_file(
                args.sheet, args.command, answer, model=model, images=hashes, run=run, **meta
            )
            human_label.write_label(target, label)
            print(f"wrote {target}; problems: {label['problems'] or 'none'}")
            return 0 if not label["problems"] else 1
        results = []
        args.output.mkdir(parents=True, exist_ok=True)
        for sheet_dir in sorted(p for p in args.sheets.iterdir() if p.is_dir()):
            if not all(
                human_label.label_path(w, sheet_dir.name).exists() for w in human_label.LABELLERS
            ):
                continue
            result = human_label.compare_sheet(sheet_dir.name, sheet_dir)
            (args.output / f"{sheet_dir.name}.json").write_text(
                json.dumps(result, indent=1, ensure_ascii=False) + "\n"
            )
            tl = result["textlayer"]
            print(
                f"{sheet_dir.name}: {len(result['disagreements'])} disagreements, "
                f"text layer {'n/a' if tl is None else len(tl)} problems"
            )
            results.append(result)
        print(human_label.summary(results))
    except human.HumanSliceError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
