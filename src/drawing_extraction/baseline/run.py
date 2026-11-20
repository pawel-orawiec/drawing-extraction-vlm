"""Run one model configuration over a benchmark split (spec P1.1).

Output directory:
  run.json             provenance: harness, prompt hash, backend identity, benchmark, command
  predictions/<id>.json  parsed JSON object (only when parsing succeeded)
  raw/<id>.txt         model text, always kept
  sheets.jsonl         one line per sheet: status, tokens, truncation, wall seconds

Scoring is done afterwards by `drawing-eval --predictions <out>/predictions`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drawing_extraction.baseline import DEFAULT_PROMPT, HARNESS_VERSION, load_prompt, prompt_sha256
from drawing_extraction.baseline.backends import Backend, BackendError
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.baseline.parse import parse_output
from drawing_extraction.evaluate import load_benchmark

RETRIES = 3


class RunError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunConfig:
    benchmark: Path
    split: str
    long_side: int
    output: Path
    prompt: str = DEFAULT_PROMPT
    limit: int | None = None
    allow_test: bool = False
    resume: bool = False


def _sheet_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {row["sheet_id"]: row for row in rows}


def run(
    config: RunConfig,
    backend: Backend,
    provenance: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, int]:
    if config.split == "test" and not config.allow_test:
        raise RunError(
            "refusing to run on test: score test only with a configuration frozen in the "
            "P1.1 decision log (pass --allow-test)"
        )
    benchmark = load_benchmark(config.benchmark, split=config.split)
    sheets = benchmark.sheets[: config.limit] if config.limit else benchmark.sheets
    if not sheets:
        raise RunError(f"no {config.split!r} sheets in {config.benchmark}")
    prompt = load_prompt(config.prompt)
    out = config.output
    run_json = out / "run.json"
    header = {
        "harness_version": HARNESS_VERSION,
        "benchmark": str(config.benchmark),
        "benchmark_version": benchmark.benchmark_version,
        "benchmark_info": json.loads((config.benchmark / "benchmark.json").read_text()),
        "split": config.split,
        "sheets_planned": len(sheets),
        "long_side_px": config.long_side,
        "prompt": config.prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "backend": backend.describe(),
        **(provenance or {}),
    }
    if run_json.exists():
        if not config.resume:
            raise RunError(f"{out} already holds a run (use --resume to continue it)")
        previous = json.loads(run_json.read_text())
        for key in ("benchmark_version", "split", "long_side_px", "prompt_sha256"):
            if previous.get(key) != header[key]:
                raise RunError(f"cannot resume: {key} differs from the existing run")
        if previous["backend"].get("model_digest") != header["backend"].get("model_digest"):
            raise RunError("cannot resume: model differs from the existing run")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    if not run_json.exists():
        run_json.write_text(json.dumps(header, indent=2, ensure_ascii=False) + "\n")

    log_path = out / "sheets.jsonl"
    done = _sheet_rows(log_path)
    counts = {"ok": 0, "invalid": 0, "error": 0, "skipped": 0}
    with log_path.open("a") as log:
        for index, sheet in enumerate(sheets, 1):
            sid = sheet.sheet_id
            if sid in done:
                counts["skipped"] += 1
                continue
            png = (config.benchmark / "sheets" / sid / "sheet.png").read_bytes()
            image = resize_long_side(png, config.long_side)
            row: dict[str, Any] = {"sheet_id": sid}
            generation = None
            for attempt in range(1, RETRIES + 1):
                try:
                    generation = backend.generate(image, prompt)
                    break
                except BackendError as exc:
                    row[f"error_{attempt}"] = str(exc)
            if generation is None:
                row["status"] = "error"
                (out / "raw" / f"{sid}.txt").write_text("")
            else:
                (out / "raw" / f"{sid}.txt").write_text(generation.text)
                parsed = parse_output(generation.text)
                if parsed.record is not None:
                    (out / "predictions" / f"{sid}.json").write_text(
                        json.dumps(parsed.record, indent=2, ensure_ascii=False) + "\n"
                    )
                row.update(
                    status="ok" if parsed.record is not None else "invalid",
                    parse_error=parsed.error,
                    prompt_tokens=generation.prompt_tokens,
                    output_tokens=generation.output_tokens,
                    truncated=generation.truncated,
                    seconds=round(generation.seconds, 3),
                    **generation.extra,
                )
            counts[row["status"]] += 1
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            if progress:
                progress(f"[{index}/{len(sheets)}] {sid}: {row['status']}")
    return counts
