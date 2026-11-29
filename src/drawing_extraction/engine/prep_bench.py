"""Offline timing of the CPU image stages S0-S3 (spec P2.1, Method 3).

One iteration prepares a batch of B sheets, from PNG bytes (already resized to
the serving size, as in P1.3) to `pixel_values` on the GPU, synchronized. A
backend reports the time of each stage for the batch; the harness times the
whole iteration as well. Rule 1: >= 20 warmup and >= 200 timed iterations;
p50 / p95 / p99 per stage and for the iteration.

Stages: `client` (S0: base64 + JSON body), `decode` (S1), `tiling` (S2: the
model's image processor, prompt expansion included), `ipc` (S3a: the hand-off
serialization), `h2d` (S3b: host-to-device copy, synchronized). A backend that
has no stage reports 0 for it. The `P2.2` baseline is S1 + S2 + S3 for B = 8
(spec P2.1, Q3).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from drawing_extraction.baseline import load_prompt, prompt_sha256
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.baseline.latency import summarize
from drawing_extraction.evaluate import load_benchmark

MIN_WARMUP = 20
MIN_TIMED = 200
STAGES = ("client", "decode", "tiling", "ipc", "h2d")
BASELINE_STAGES = ("decode", "tiling", "ipc", "h2d")  # S1 + S2 + S3


class PrepBenchError(RuntimeError):
    pass


@dataclass
class BatchTimes:
    """One prepared batch: seconds per stage, prompt tokens per sheet, cache hits."""

    stages: dict[str, float]
    prompt_tokens: list[int]
    cache_hits: int = 0


class PrepBackend(Protocol):
    def describe(self) -> dict[str, Any]: ...

    def prepare(self, pngs: Sequence[bytes], prompt: str) -> BatchTimes: ...


@dataclass(frozen=True)
class PrepConfig:
    benchmark: Path
    output: Path
    batch: int = 1
    split: str = "dev"
    long_side: int = 2560
    prompt: str = "extract-v3"
    warmup: int = MIN_WARMUP
    timed: int = MIN_TIMED
    expect_prompt_tokens: int | None = None  # P1.3 served 5552 for every dev sheet


@dataclass
class Iteration:
    index: int
    phase: str
    sheet_ids: list[str]
    seconds: float
    times: BatchTimes = field(repr=False)

    def row(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "phase": self.phase,
            "sheet_ids": self.sheet_ids,
            "seconds": self.seconds,
            "stages": self.times.stages,
            "prompt_tokens": self.times.prompt_tokens,
            "cache_hits": self.times.cache_hits,
        }


def batches(sheet_ids: Sequence[str], batch: int, count: int) -> list[list[int]]:
    """`count` batches of `batch` indices, cycling through the sheets in order (as P1.3)."""
    if batch < 1:
        raise PrepBenchError(f"batch must be >= 1, got {batch}")
    n = len(sheet_ids)
    return [[(i * batch + j) % n for j in range(batch)] for i in range(count)]


def summarize_prep(iterations: Sequence[Iteration]) -> dict[str, Any]:
    timed = [it for it in iterations if it.phase == "timed"]
    if not timed:
        raise PrepBenchError("no timed iterations")
    stages = {s: summarize([it.times.stages.get(s, 0.0) for it in timed]) for s in STAGES}
    baseline = [sum(it.times.stages.get(s, 0.0) for s in BASELINE_STAGES) for it in timed]
    staged = [sum(it.times.stages.get(s, 0.0) for s in STAGES) for it in timed]
    return {
        "timed_iterations": len(timed),
        "sheets_per_iteration": len(timed[0].sheet_ids),
        "seconds_per_iteration": summarize([it.seconds for it in timed]),
        "stages": stages,
        "baseline_s1_s3": summarize(baseline),
        # stage times should account for the iteration; a large rest means a missed stage
        "unstaged_fraction_mean": 1 - sum(staged) / sum(it.seconds for it in timed),
        "cache_hits": sum(it.times.cache_hits for it in timed),
        "prompt_tokens": sorted({t for it in timed for t in it.times.prompt_tokens}),
    }


def run_prep_bench(
    config: PrepConfig,
    backend: PrepBackend,
    provenance: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    if config.split != "dev":
        raise PrepBenchError("spec P2.1 uses dev only")
    if config.warmup < MIN_WARMUP or config.timed < MIN_TIMED:
        raise PrepBenchError(
            f"rule 1 needs >= {MIN_WARMUP} warmup and >= {MIN_TIMED} timed iterations"
        )
    out = config.output
    if out.exists():
        raise PrepBenchError(f"{out} exists; results are never overwritten")
    benchmark = load_benchmark(config.benchmark, split=config.split)
    sheet_ids = [s.sheet_id for s in benchmark.sheets]
    if not sheet_ids:
        raise PrepBenchError(f"no {config.split!r} sheets in {config.benchmark}")
    prompt = load_prompt(config.prompt)
    pngs = [
        resize_long_side(
            (config.benchmark / "sheets" / sid / "sheet.png").read_bytes(), config.long_side
        )
        for sid in sheet_ids
    ]
    plan = batches(sheet_ids, config.batch, config.warmup + config.timed)
    iterations: list[Iteration] = []
    for i, idx in enumerate(plan):
        phase = "warmup" if i < config.warmup else "timed"
        start = clock()
        times = backend.prepare([pngs[k] for k in idx], prompt)
        seconds = clock() - start
        if len(times.prompt_tokens) != len(idx):
            raise PrepBenchError("backend returned a wrong number of prompt-token counts")
        expected = config.expect_prompt_tokens
        if expected is not None and any(t != expected for t in times.prompt_tokens):
            raise PrepBenchError(
                f"prompt tokens {times.prompt_tokens} differ from the served {expected}: "
                "the prepared input is not the one P1.3 served"
            )
        iterations.append(Iteration(i, phase, [sheet_ids[k] for k in idx], seconds, times))
        if progress and (i + 1) % 20 == 0:
            progress(f"{i + 1}/{len(plan)} iterations")
    summary = summarize_prep(iterations)
    header = {
        "harness_version": 1,
        "kind": "prep-bench",
        "spec": "docs/specs/p2-1-nsys-audit.md",
        "benchmark": str(config.benchmark),
        "split": config.split,
        "long_side_px": config.long_side,
        "prompt": config.prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "batch": config.batch,
        "warmup_iterations": config.warmup,
        "timed_iterations": config.timed,
        "backend": backend.describe(),
        **(provenance or {}),
        "summary": summary,
    }
    out.mkdir(parents=True)
    with (out / "iterations.jsonl").open("w") as fh:
        for it in iterations:
            fh.write(json.dumps(it.row()) + "\n")
    (out / "run.json").write_text(json.dumps(header, indent=1) + "\n")
    return header


@dataclass
class FakePrep:
    """Deterministic backend for tests: fixed seconds per stage and sheet."""

    per_sheet: dict[str, float]
    prompt_tokens: int = 5552
    hits_every: int = 0  # every n-th sheet is a cache hit (0: never)
    _seen: int = 0

    def describe(self) -> dict[str, Any]:
        return {"engine": "fake", "per_sheet": self.per_sheet}

    def prepare(self, pngs: Sequence[bytes], prompt: str) -> BatchTimes:
        hits = 0
        for _ in pngs:
            self._seen += 1
            hits += bool(self.hits_every and self._seen % self.hits_every == 0)
        n = len(pngs)
        return BatchTimes(
            {s: v * n for s, v in self.per_sheet.items()}, [self.prompt_tokens] * n, hits
        )
