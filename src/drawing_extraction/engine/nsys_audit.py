"""GPU busy time, idle gaps and their causes from an Nsight Systems SQLite export.

Spec P2.1 (Definitions). Input: `nsys export --type sqlite` of one traced run.
Used tables (a missing table counts as empty): CUPTI_ACTIVITY_KIND_KERNEL,
_MEMCPY, _MEMSET (GPU work), CUPTI_ACTIVITY_KIND_RUNTIME (the launching thread
of each kernel, joined on process and correlation id), NVTX_EVENTS (ranges:
our NVTX marks and nsys Python function tracing), StringIds.

- GPU busy: union of kernel, memcpy and memset intervals.
- Idle gap: a maximal interval inside the window with no GPU work, >= min_gap.
- Attribution: the part of each gap covered by a cause's ranges; "no request
  in flight" is the part outside every request range. A cause config maps
  range names (regular expressions, `re.search`) to causes and stages.
- Stage kernel time: a kernel belongs to a stage when its launch call starts
  inside a range of that stage on the same thread.

Times in the export are integer nanoseconds; results are in seconds.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from drawing_extraction.baseline.latency import summarize

NS = 1e-9
Interval = tuple[int, int]


@dataclass(frozen=True)
class Range:
    name: str
    start: int
    end: int
    tid: int  # nsys globalTid


@dataclass(frozen=True)
class Kernel:
    start: int
    end: int
    name: str
    launch_tid: int | None
    launch_start: int | None


@dataclass
class Trace:
    kernels: list[Kernel] = field(default_factory=list)
    copies: list[Interval] = field(default_factory=list)  # memcpy + memset
    ranges: list[Range] = field(default_factory=list)


def pid_of(global_id: int) -> int:
    """nsys globalTid / globalPid layout: the process id sits in bits 24-47."""
    return (global_id >> 24) & 0xFFFFFF


def _tables(con: sqlite3.Connection) -> set[str]:
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


def load_trace(path: Path) -> Trace:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = _tables(con)
        strings: dict[int, str] = {}
        if "StringIds" in tables:
            strings = {int(i): str(v) for i, v in con.execute("SELECT id, value FROM StringIds")}
        launches: dict[tuple[int, int], tuple[int, int]] = {}
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            for tid, corr, start in con.execute(
                "SELECT globalTid, correlationId, start FROM CUPTI_ACTIVITY_KIND_RUNTIME"
            ):
                launches[(pid_of(int(tid)), int(corr))] = (int(tid), int(start))
        trace = Trace()
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            cols = _columns(con, "CUPTI_ACTIVITY_KIND_KERNEL")
            name_col = "shortName" if "shortName" in cols else "demangledName"
            for start, end, name_id, gpid, corr in con.execute(
                f"SELECT start, end, {name_col}, globalPid, correlationId "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL"
            ):
                launch = launches.get((pid_of(int(gpid)), int(corr)))
                trace.kernels.append(
                    Kernel(
                        int(start),
                        int(end),
                        strings.get(int(name_id), str(name_id)),
                        launch[0] if launch else None,
                        launch[1] if launch else None,
                    )
                )
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table in tables:
                trace.copies += [
                    (int(s), int(e)) for s, e in con.execute(f"SELECT start, end FROM {table}")
                ]
        if "NVTX_EVENTS" in tables:
            for start, end, text, text_id, tid in con.execute(
                "SELECT start, end, text, textId, globalTid FROM NVTX_EVENTS "
                "WHERE end IS NOT NULL AND end > start"
            ):
                name = text if text is not None else strings.get(int(text_id or -1), "")
                trace.ranges.append(Range(str(name), int(start), int(end), int(tid or 0)))
        return trace
    finally:
        con.close()


def union(intervals: Iterable[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def clip(intervals: Iterable[Interval], window: Interval) -> list[Interval]:
    lo, hi = window
    return [(max(s, lo), min(e, hi)) for s, e in intervals if e > lo and s < hi]


def length(intervals: Iterable[Interval]) -> int:
    return sum(e - s for s, e in union(intervals))


def overlap(merged_a: Sequence[Interval], merged_b: Sequence[Interval]) -> int:
    """Total length of the intersection of two merged, sorted interval lists."""
    i = j = total = 0
    while i < len(merged_a) and j < len(merged_b):
        lo = max(merged_a[i][0], merged_b[j][0])
        hi = min(merged_a[i][1], merged_b[j][1])
        if hi > lo:
            total += hi - lo
        if merged_a[i][1] < merged_b[j][1]:
            i += 1
        else:
            j += 1
    return total


def gaps(busy: Sequence[Interval], window: Interval) -> list[Interval]:
    """Maximal intervals of the window not covered by the (merged) busy list."""
    out: list[Interval] = []
    cursor = window[0]
    for start, end in clip(busy, window):
        if start > cursor:
            out.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < window[1]:
        out.append((cursor, window[1]))
    return out


def matching(ranges: Iterable[Range], patterns: Sequence[str]) -> list[Range]:
    compiled = [re.compile(p) for p in patterns]
    return [r for r in ranges if any(c.search(r.name) for c in compiled)]


def request_window(requests: Sequence[Range], skip: int, concurrency: int = 1) -> Interval:
    """The part of the trace where every request in flight has its range.

    After skipping `skip` ranges (warmup), a closed loop at concurrency C has
    only captured requests in flight from the C-th captured start, and until
    the C-th last captured end (requests cut by the capture edges have no
    range). For C = 1: from the first start to the last end.
    """
    kept = sorted(requests, key=lambda r: r.start)[skip:]
    if len(kept) < concurrency:
        raise ValueError(
            f"{len(requests)} request ranges, none left after skipping {skip} at C={concurrency}"
        )
    ends = sorted(r.end for r in kept)
    start, end = kept[concurrency - 1].start, ends[-concurrency]
    if end <= start:
        raise ValueError("the trace window is empty; capture more requests")
    return (start, end)


@dataclass(frozen=True)
class AuditConfig:
    """Range names (regular expressions) per role; from the probe (spec P2.1, Method 1)."""

    request: Sequence[str]
    causes: Mapping[str, Sequence[str]]  # idle-gap causes, e.g. decode, tiling, framework
    stages: Mapping[str, Sequence[str]]  # stages whose kernels and durations are reported
    min_gap_ns: int = 1_000_000  # 1 ms
    closure_stages: Sequence[str] | None = None  # non-nesting stages summed for closure (all)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> AuditConfig:
        return cls(
            request=list(data["request"]),
            causes={k: list(v) for k, v in data["causes"].items()},
            stages={k: list(v) for k, v in data["stages"].items()},
            min_gap_ns=int(float(data.get("min_gap_ms", 1.0)) * 1_000_000),
            closure_stages=data.get("closure_stages"),
        )


def audit(
    trace: Trace, config: AuditConfig, skip_requests: int = 0, concurrency: int = 1
) -> dict[str, Any]:
    requests = matching(trace.ranges, config.request)
    window = request_window(requests, skip_requests, concurrency)
    span = window[1] - window[0]
    gpu = [(k.start, k.end) for k in trace.kernels] + trace.copies
    busy = union(clip(gpu, window))
    idle = gaps(busy, window)
    big = [g for g in idle if g[1] - g[0] >= config.min_gap_ns]
    big_total = sum(e - s for s, e in big)

    in_flight = union(clip([(r.start, r.end) for r in requests], window))
    causes: dict[str, list[Interval]] = {
        name: union(clip([(r.start, r.end) for r in matching(trace.ranges, pats)], window))
        for name, pats in config.causes.items()
    }
    no_request = gaps(in_flight, window)
    per_cause = {name: overlap(big, ivs) for name, ivs in causes.items()}
    per_cause["no request in flight"] = overlap(big, no_request)
    covered = union([iv for ivs in causes.values() for iv in ivs] + no_request)
    attributed = overlap(big, covered)

    stage_ranges = {name: matching(trace.ranges, pats) for name, pats in config.stages.items()}
    stages: dict[str, Any] = {}
    for name, ranges in stage_ranges.items():
        inside = [r for r in ranges if r.start >= window[0] and r.end <= window[1]]
        kernel_ns = [_kernel_time(trace.kernels, r) for r in inside]
        stages[name] = {
            "ranges": len(inside),
            "seconds": summarize([(r.end - r.start) * NS for r in inside]) if inside else None,
            "kernel_seconds": summarize([k * NS for k in kernel_ns]) if inside else None,
            "kernel_seconds_total": sum(kernel_ns) * NS,
        }

    return {
        "window_seconds": span * NS,
        "window": {"start_ns": window[0], "end_ns": window[1], "concurrency": concurrency},
        "requests_in_window": sum(
            1 for r in requests if window[0] <= r.start and r.end <= window[1]
        ),
        "gpu_busy_seconds": length(busy) * NS,
        "gpu_busy_fraction": length(busy) / span if span else None,
        "idle_seconds": (span - length(busy)) * NS,
        "gaps": {
            "min_gap_seconds": config.min_gap_ns * NS,
            "count": len(big),
            "seconds": big_total * NS,
            "small_gaps_seconds": (span - length(busy) - big_total) * NS,
            "duration": summarize([(e - s) * NS for s, e in big]) if big else None,
        },
        "attribution": {
            "seconds_by_cause": {k: v * NS for k, v in per_cause.items()},
            "attributed_seconds": attributed * NS,
            "unattributed_seconds": (big_total - attributed) * NS,
            "attributed_fraction": attributed / big_total if big_total else None,
            "note": "causes may overlap (several requests at once); their sum can exceed the gaps",
        },
        "stages": stages,
    }


def _kernel_time(kernels: Sequence[Kernel], r: Range) -> int:
    return sum(
        k.end - k.start
        for k in kernels
        if k.launch_tid == r.tid
        and k.launch_start is not None
        and r.start <= k.launch_start < r.end
    )


def closure(trace: Trace, config: AuditConfig, skip_requests: int = 0) -> dict[str, Any]:
    """C = 1 only: per request, the stage ranges inside it against its latency (gate point 5)."""
    requests = sorted(matching(trace.ranges, config.request), key=lambda r: r.start)[skip_requests:]
    names = list(config.closure_stages or config.stages)
    stage_ranges = {name: matching(trace.ranges, config.stages[name]) for name in names}
    latencies: list[float] = []
    ratios: list[float] = []
    per_stage_rows: list[dict[str, float]] = []
    for req in requests:
        per_stage = {
            name: sum(r.end - r.start for r in ranges if req.start <= r.start < req.end) * NS
            for name, ranges in stage_ranges.items()
        }
        latency = (req.end - req.start) * NS
        latencies.append(latency)
        ratios.append(sum(per_stage.values()) / latency)
        per_stage_rows.append(per_stage)
    if not latencies:
        return {"requests": 0}
    return {
        "requests": len(latencies),
        "latency_seconds": summarize(latencies),
        "stage_sum_ratio": summarize(ratios),
        "stage_seconds": {
            name: summarize([row[name] for row in per_stage_rows]) for name in stage_ranges
        },
    }
