"""Latency run per AGENTS.md rule 1 (spec P1.1, "Measurements and outputs").

Batch 1, one configuration, `dev` sheets cycled. At least 20 warmup requests
are run and discarded, then at least 200 timed requests. The backend times
only `generate` (prefill + decode) with `torch.cuda.synchronize()` at both
boundaries; image resizing and the processor run before the clock starts and
are not included. Every timed request must succeed: an error aborts the run,
because a latency distribution with silent gaps is not a measurement.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drawing_extraction.baseline import DEFAULT_PROMPT, HARNESS_VERSION, load_prompt, prompt_sha256
from drawing_extraction.baseline.backends import Backend
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.evaluate import load_benchmark

MIN_WARMUP = 20
MIN_TIMED = 200


class LatencyError(RuntimeError):
    pass


@dataclass(frozen=True)
class LatencyConfig:
    benchmark: Path
    long_side: int
    output: Path  # JSON file
    prompt: str = DEFAULT_PROMPT
    warmup: int = MIN_WARMUP
    timed: int = MIN_TIMED


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in (0, 100]): an observed value, never interpolated."""
    if not values:
        raise ValueError("no values")
    if not 0 < q <= 100:
        raise ValueError(f"q must be in (0, 100], got {q}")
    ordered = sorted(values)
    return ordered[max(math.ceil(q / 100 * len(ordered)) - 1, 0)]


def summarize(values: Sequence[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
    }


def measure(
    config: LatencyConfig,
    backend: Backend,
    provenance: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if config.warmup < MIN_WARMUP or config.timed < MIN_TIMED:
        raise LatencyError(
            f"rule 1 needs >= {MIN_WARMUP} warmup and >= {MIN_TIMED} timed requests "
            f"(got {config.warmup} and {config.timed})"
        )
    if config.output.exists():
        raise LatencyError(f"{config.output} exists; latency results are never overwritten")
    sheets = load_benchmark(config.benchmark, split="dev").sheets
    if not sheets:
        raise LatencyError(f"no dev sheets in {config.benchmark}")
    prompt = load_prompt(config.prompt)
    images = [
        resize_long_side(
            (config.benchmark / "sheets" / s.sheet_id / "sheet.png").read_bytes(), config.long_side
        )
        for s in sheets
    ]
    requests: list[dict[str, Any]] = []
    total = config.warmup + config.timed
    for i in range(total):
        index = i % len(sheets)
        generation = backend.generate(images[index], prompt)  # BackendError aborts the run
        phase = "warmup" if i < config.warmup else "timed"
        requests.append(
            {
                "phase": phase,
                "sheet_id": sheets[index].sheet_id,
                "seconds": generation.seconds,
                "prompt_tokens": generation.prompt_tokens,
                "output_tokens": generation.output_tokens,
                "truncated": generation.truncated,
                **{k: v for k, v in generation.extra.items() if k != "image_grid_thw"},
            }
        )
        if progress and (i + 1) % 10 == 0:
            progress(f"[{i + 1}/{total}] {phase} {generation.seconds:.2f} s")
    timed = [r for r in requests if r["phase"] == "timed"]
    seconds = [r["seconds"] for r in timed]
    per_token = [r["seconds"] / r["output_tokens"] * 1000 for r in timed if r["output_tokens"]]
    result = {
        "harness_version": HARNESS_VERSION,
        "kind": "latency",
        "scope": "backend.generate (prefill + decode), batch 1, concurrency 1, "
        "torch.cuda.synchronize() at both boundaries; image resize and processor excluded",
        "benchmark": str(config.benchmark),
        "benchmark_version": load_benchmark(config.benchmark, split="dev").benchmark_version,
        "split": "dev",
        "long_side_px": config.long_side,
        "prompt": config.prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "warmup_requests": config.warmup,
        "timed_requests": config.timed,
        "backend": backend.describe(),
        **(provenance or {}),
        "summary": {
            "seconds_per_sheet": summarize(seconds),
            "ms_per_output_token": summarize(per_token),
            "output_tokens": summarize([float(r["output_tokens"] or 0) for r in timed]),
            "truncated": sum(bool(r["truncated"]) for r in timed),
        },
        "requests": requests,
    }
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result
