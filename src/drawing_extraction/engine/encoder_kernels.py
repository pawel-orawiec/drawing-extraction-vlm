"""GPU kernel time of the vision encoder per call, from an Nsight Systems export (spec P2.2).

A kernel belongs to an encoder call when the host thread that launched it is
the call's thread and the launch falls inside the call's NVTX range
(`EncoderRunner.execute_mm_encoder`, from the P2.1 Python function trace).
Kernel durations are summed per call, so the figure is GPU work, not wall
time; groups are by kernel name.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from drawing_extraction.engine.nsys_audit import Kernel, Range, Trace

ENCODER_RANGE = r"EncoderRunner\.execute_mm_encoder$"
GROUPS: Mapping[str, str] = {
    "attention": r"flash_fwd|_attn_kernel",
    "int8_preparation": r"_quant_kernel|_mean_partial_kernel",
    "gemm": r"gemm|cutlass|xmma|cublas|Kernel2$|_mma_",
}
NS_PER_MS = 1e6


def group_of(name: str, groups: Mapping[str, str] = GROUPS) -> str:
    for group, pattern in groups.items():
        if re.search(pattern, name):
            return group
    return "other"


def calls(trace: Trace, pattern: str = ENCODER_RANGE) -> list[tuple[Range, list[Kernel]]]:
    """Each encoder call with the kernels launched inside it."""
    rx = re.compile(pattern)
    ranges = sorted((r for r in trace.ranges if rx.search(r.name)), key=lambda r: r.start)
    out: list[tuple[Range, list[Kernel]]] = [(r, []) for r in ranges]
    for k in trace.kernels:
        if k.launch_start is None:
            continue
        for r, ks in out:
            if r.tid == k.launch_tid and r.start <= k.launch_start <= r.end:
                ks.append(k)
                break
    return out


def breakdown(trace: Trace, pattern: str = ENCODER_RANGE, skip: int = 0) -> dict[str, Any]:
    """Kernel ms per encoder call by group (mean, median) and the largest kernels by name."""
    found = calls(trace, pattern)[skip:]
    found = [(r, ks) for r, ks in found if ks]
    if not found:
        raise ValueError("no encoder calls with kernels in the trace")
    per_call: list[dict[str, float]] = []
    by_name: dict[str, float] = defaultdict(float)
    for _, ks in found:
        row: dict[str, float] = defaultdict(float)
        for k in ks:
            ms = (k.end - k.start) / NS_PER_MS
            row[group_of(k.name)] += ms
            row["total"] += ms
            by_name[k.name] += ms
        per_call.append(dict(row))
    keys = sorted({k for row in per_call for k in row})
    n = len(found)
    return {
        "encoder_calls": n,
        "kernels_per_call_mean": statistics.fmean(len(ks) for _, ks in found),
        "ms_per_call_mean": {
            k: statistics.fmean(row.get(k, 0.0) for row in per_call) for k in keys
        },
        "ms_per_call_median": {
            k: statistics.median(row.get(k, 0.0) for row in per_call) for k in keys
        },
        "top_kernels_ms_per_call": {
            name: ms / n for name, ms in sorted(by_name.items(), key=lambda x: -x[1])[:15]
        },
    }


def compare(base: Mapping[str, Any], new: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """Speed-up base / new of the per-call means."""
    b, m = base["ms_per_call_mean"], new["ms_per_call_mean"]
    return {k: b.get(k, 0.0) / m[k] for k in keys if m.get(k)}
