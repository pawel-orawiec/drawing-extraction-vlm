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
  range names (regular expressions, `re.search`) to causes and stages. A
  cause entry can also be a derived interval, `{"from": A, "to": B,
  "from_edge": "end"}`: from each A range's end (or start) to the start of
  the next B range, for hand-offs that run no Python function (a socket
  copy between processes, an HTTP body arriving).
- Stage kernel time: a kernel belongs to a stage when its launch call starts
  inside a range of that stage on the same thread.

Times in the export are integer nanoseconds; results are in seconds.
"""

from __future__ import annotations

import bisect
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


Pattern = str | Mapping[str, str]


def derived(ranges: Sequence[Range], spec: Mapping[str, str]) -> list[Range]:
    """Intervals from each `from` range's edge to the start of the next `to` range.

    The next `to` range must start before the next `from` range does;
    otherwise that `from` range has no interval.
    """
    edge = spec.get("from_edge", "end")
    if edge not in ("start", "end"):
        raise ValueError(f"from_edge must be start or end, got {edge!r}")
    sources = sorted(matching(ranges, [spec["from"]]), key=lambda r: r.start)
    targets = sorted(r.start for r in matching(ranges, [spec["to"]]))
    out: list[Range] = []
    for i, src in enumerate(sources):
        t0 = src.end if edge == "end" else src.start
        j = bisect.bisect_left(targets, t0)
        nxt = sources[i + 1].start if i + 1 < len(sources) else None
        if j < len(targets) and (nxt is None or targets[j] <= nxt):
            out.append(Range(f"{spec['from']} -> {spec['to']}", t0, targets[j], src.tid))
    return out


def cause_ranges(ranges: Sequence[Range], patterns: Sequence[Pattern]) -> list[Range]:
    names = [p for p in patterns if isinstance(p, str)]
    out = matching(ranges, names) if names else []
    for p in patterns:
        if not isinstance(p, str):
            out += derived(ranges, p)
    return out


TRUNCATION_NS = 1_000_000  # a range ending this close to the trace's last range end


def trace_end(trace: Trace) -> int:
    """End of the last range in the trace: where `nsys stop` closed the ranges still open."""
    return max((r.end for r in trace.ranges), default=0)


def complete(ranges: Iterable[Range], end: int) -> list[Range]:
    """The ranges not cut by the trace stop (nsys closes open ranges at the stop)."""
    return [r for r in ranges if r.end < end - TRUNCATION_NS]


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
class ClosureStage:
    """One stage of the per-request closure (spec P2.1, Definitions and gate point 5).

    kind `ranges`: the CPU time covered by the matching ranges in the request.
    kind `kernels`: GPU time of the kernels launched inside the matching ranges;
    `steps = (lo, hi)` keeps, per pattern, only the request's lo-th to hi-th
    matching range (for example the prefill steps). kind `tail`: from the end
    of the last kernel launched in the matching ranges to the request end.
    `minus` subtracts other stages' values (a nested stage counted once).
    """

    name: str
    kind: str
    patterns: Sequence[Pattern]
    steps: tuple[int, int | None] | None = None
    minus: Sequence[str] = ()

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ClosureStage:
        kind = str(data["kind"])
        if kind not in ("ranges", "kernels", "tail"):
            raise ValueError(f"closure stage kind must be ranges, kernels or tail: {kind!r}")
        steps = data.get("steps")
        return cls(
            name=str(data["stage"]),
            kind=kind,
            patterns=[p if isinstance(p, str) else dict(p) for p in data["patterns"]],
            steps=None
            if steps is None
            else (int(steps[0]), None if steps[1] is None else int(steps[1])),
            minus=list(data.get("minus", [])),
        )


@dataclass(frozen=True)
class AuditConfig:
    """Range names (regular expressions) per role; from the probe (spec P2.1, Method 1)."""

    request: Sequence[str]
    causes: Mapping[str, Sequence[Pattern]]  # idle-gap causes; a pattern or a derived interval
    stages: Mapping[str, Sequence[str]]  # stages whose kernels and durations are reported
    min_gap_ns: int = 1_000_000  # 1 ms
    closure_stages: Sequence[str] | None = None  # non-nesting stages summed for closure (all)
    closure: Sequence[ClosureStage] | None = None  # replaces closure_stages when given
    fixed_stages: Sequence[str] = ()  # closure stages forming the fixed part (S0-S5)
    fixed_reference_seconds: float | None = None  # P1.3 fixed part, for gate point 5

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> AuditConfig:
        return cls(
            request=list(data["request"]),
            causes={
                k: [p if isinstance(p, str) else dict(p) for p in v]
                for k, v in data["causes"].items()
            },
            stages={k: list(v) for k, v in data["stages"].items()},
            min_gap_ns=int(float(data.get("min_gap_ms", 1.0)) * 1_000_000),
            closure_stages=data.get("closure_stages"),
            closure=[ClosureStage.from_json(c) for c in data["closure"]]
            if "closure" in data
            else None,
            fixed_stages=list(data.get("fixed_stages", [])),
            fixed_reference_seconds=data.get("fixed_reference_seconds"),
        )


def audit(
    trace: Trace, config: AuditConfig, skip_requests: int = 0, concurrency: int = 1
) -> dict[str, Any]:
    end = trace_end(trace)
    seen = matching(trace.ranges, config.request)
    requests = complete(seen, end)
    # requests cut by the stop were still in flight: they bound the window, but have no duration
    window = request_window(seen, skip_requests, concurrency)
    span = window[1] - window[0]
    gpu = [(k.start, k.end) for k in trace.kernels] + trace.copies
    busy = union(clip(gpu, window))
    idle = gaps(busy, window)
    big = [g for g in idle if g[1] - g[0] >= config.min_gap_ns]
    big_total = sum(e - s for s, e in big)

    in_flight = union(clip([(r.start, r.end) for r in seen], window))
    causes: dict[str, list[Interval]] = {
        name: union(clip([(r.start, r.end) for r in cause_ranges(trace.ranges, pats)], window))
        for name, pats in config.causes.items()
    }
    no_request = gaps(in_flight, window)
    per_cause = {name: overlap(big, ivs) for name, ivs in causes.items()}
    per_cause["no request in flight"] = overlap(big, no_request)
    covered = union([iv for ivs in causes.values() for iv in ivs] + no_request)
    attributed = overlap(big, covered)

    stage_ranges = {
        name: complete(matching(trace.ranges, pats), end) for name, pats in config.stages.items()
    }
    index = KernelIndex(trace.kernels)
    stages: dict[str, Any] = {}
    for name, ranges in stage_ranges.items():
        inside = [r for r in ranges if r.start >= window[0] and r.end <= window[1]]
        kernel_ns = [index.time(r) for r in inside]
        stages[name] = {
            "ranges": len(inside),
            "seconds": summarize([(r.end - r.start) * NS for r in inside]) if inside else None,
            "kernel_seconds": summarize([k * NS for k in kernel_ns]) if inside else None,
            "kernel_seconds_total": sum(kernel_ns) * NS,
        }

    return {
        "window_seconds": span * NS,
        "window": {"start_ns": window[0], "end_ns": window[1], "concurrency": concurrency},
        "requests_truncated": len(seen) - len(requests),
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


class KernelIndex:
    """Kernel GPU time by launching thread and launch time, for range lookups.

    Per thread, kernels sorted by launch start with a prefix sum of their
    durations: the time of the kernels launched inside a range is two binary
    searches.
    """

    def __init__(self, kernels: Iterable[Kernel]) -> None:
        by_tid: dict[int, list[tuple[int, int, int]]] = {}
        for k in kernels:
            if k.launch_tid is not None and k.launch_start is not None:
                by_tid.setdefault(k.launch_tid, []).append((k.launch_start, k.start, k.end))
        self._starts: dict[int, list[int]] = {}
        self._ends: dict[int, list[int]] = {}
        self._prefix: dict[int, list[int]] = {}
        for tid, rows in by_tid.items():
            rows.sort()
            self._starts[tid] = [r[0] for r in rows]
            self._ends[tid] = [r[2] for r in rows]
            prefix = [0]
            for _, start, end in rows:
                prefix.append(prefix[-1] + end - start)
            self._prefix[tid] = prefix

    def _slice(self, r: Range) -> tuple[int, int]:
        starts = self._starts.get(r.tid, [])
        return bisect.bisect_left(starts, r.start), bisect.bisect_left(starts, r.end)

    def last_end(self, r: Range) -> int | None:
        """Latest end of the kernels launched inside `r`, or None."""
        lo, hi = self._slice(r)
        return max(self._ends[r.tid][lo:hi]) if hi > lo else None

    def time(self, r: Range) -> int:
        """GPU ns of the kernels launched on `r.tid` with `r.start <= launch < r.end`."""
        if r.tid not in self._starts:
            return 0
        lo, hi = self._slice(r)
        return self._prefix[r.tid][hi] - self._prefix[r.tid][lo]


def _stage_ns(stage: ClosureStage, ranges: Sequence[Sequence[Range]], req: Range,
              index: KernelIndex) -> tuple[int, list[int]]:  # fmt: skip
    """Value of one closure stage in one request, and the kernel ns of each kept range."""
    kept: list[Range] = []
    for per_pattern in ranges:
        inside = [r for r in per_pattern if req.start <= r.start < req.end]
        if stage.steps is not None:
            inside = inside[stage.steps[0] : stage.steps[1]]
        kept += inside
    if stage.kind == "ranges":
        return length(clip([(r.start, r.end) for r in kept], (req.start, req.end))), []
    if stage.kind == "kernels":
        per_range = [index.time(r) for r in kept]
        return sum(per_range), per_range
    ends = [e for e in (index.last_end(r) for r in kept) if e is not None]
    return (max(0, req.end - max(ends)) if ends else 0), []


def closure(trace: Trace, config: AuditConfig, skip_requests: int = 0) -> dict[str, Any]:
    """C = 1 only: per request, the stage times against its latency (gate point 5)."""
    seen = matching(trace.ranges, config.request)
    requests = sorted(complete(seen, trace_end(trace)), key=lambda r: r.start)[skip_requests:]
    stages = list(config.closure or [])
    if not stages:
        names = list(config.closure_stages or config.stages)
        stages = [ClosureStage(n, "ranges", list(config.stages[n])) for n in names]
    known = {st.name for st in stages}
    for st in stages:
        if set(st.minus) - known:
            raise ValueError(f"closure stage {st.name!r} subtracts unknown stages {st.minus}")
    per_pattern = {
        st.name: [
            sorted(cause_ranges(trace.ranges, [p]), key=lambda r: r.start) for p in st.patterns
        ]
        for st in stages
    }
    index = KernelIndex(trace.kernels)
    rows: list[dict[str, float]] = []
    step_ns: dict[str, list[int]] = {st.name: [] for st in stages if st.kind == "kernels"}
    latencies: list[float] = []
    for req in requests:
        raw: dict[str, int] = {}
        for st in stages:
            raw[st.name], per_range = _stage_ns(st, per_pattern[st.name], req, index)
            if st.kind == "kernels":
                step_ns[st.name] += per_range
        row = {st.name: max(0, raw[st.name] - sum(raw[m] for m in st.minus)) * NS for st in stages}
        rows.append(row)
        latencies.append((req.end - req.start) * NS)
    if not rows:
        return {"requests": 0}
    sums = [sum(row.values()) for row in rows]
    result: dict[str, Any] = {
        "requests": len(rows),
        "requests_truncated": len(seen) - len(complete(seen, trace_end(trace))),
        "latency_seconds": summarize(latencies),
        "stage_sum_seconds": summarize(sums),
        "stage_sum_ratio": summarize([s / lat for s, lat in zip(sums, latencies, strict=True)]),
        "stage_seconds": {st.name: summarize([row[st.name] for row in rows]) for st in stages},
        # evidence for the step split: each kept range's kernel time (before `minus`)
        "range_kernel_seconds": {
            name: {"min": min(v) * NS, "max": max(v) * NS, "count": len(v)}
            for name, v in step_ns.items()
            if v
        },
    }
    if config.fixed_stages:
        fixed = [sum(row[n] for n in config.fixed_stages) for row in rows]
        result["fixed_stages"] = list(config.fixed_stages)
        result["fixed_seconds"] = summarize(fixed)
        ref = config.fixed_reference_seconds
        if ref:
            result["fixed_reference_seconds"] = ref
            result["fixed_ratio_p50"] = result["fixed_seconds"]["p50"] / ref
    return result
