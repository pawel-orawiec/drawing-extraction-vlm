"""P2.1: compare a traced run with its untraced P1.3 run (spec P2.1, Method 2; Failure behaviour).

Usage: python scripts/p2_1_compare.py RUN_DIR P1_3_RUN_DIR [--max-overhead 0.10]
Writes RUN_DIR/compare.json and prints it:

- throughput: documents/s over the whole timed phase, traced / untraced;
- latency in the trace window: the timed requests that started after the
  trace start command finished and ended before the stop command began,
  against the P1.3 latency of the same sheets (median of the per-sheet
  ratios), so the comparison is like-for-like per sheet;
- answers: the first timed answer per sheet, byte-equal to P1.3's or not.

An overhead above the limit (either measure) sets `overhead_above_limit`;
the audit then takes stage times from the offline timing (spec, Method 1).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _requests(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]


def compare(run: Path, ref: Path, max_overhead: float = 0.10) -> dict[str, Any]:
    head, ref_head = (json.loads((d / "run.json").read_text()) for d in (run, ref))
    for key in ("concurrency", "split", "long_side_px", "prompt_sha256", "warmup_requests"):
        if head.get(key) != ref_head.get(key):
            raise ValueError(f"not like-for-like: {key} {head.get(key)} vs {ref_head.get(key)}")
    dps, ref_dps = (h["summary"]["documents_per_second"] for h in (head, ref_head))
    events = {e["event"]: e for e in head.get("trace_window", {}).get("events", [])}
    timed = [r for r in _requests(run) if r["phase"] == "timed"]
    ref_by_sheet: dict[str, list[float]] = {}
    for r in _requests(ref):
        if r["phase"] == "timed":
            ref_by_sheet.setdefault(r["sheet_id"], []).append(r["seconds"])
    ratios: list[float] = []
    if "start" in events and "stop" in events:
        lo, hi = events["start"]["end"], events["stop"]["start"]
        for r in timed:
            if lo <= r["start"] and r["end"] <= hi and r["sheet_id"] in ref_by_sheet:
                ratios.append(r["seconds"] / statistics.median(ref_by_sheet[r["sheet_id"]]))
    same = differ = 0
    differing: list[str] = []
    for f in sorted((run / "raw").glob("*.txt")):
        other = ref / "raw" / f.name
        if not other.exists():
            continue
        if f.read_bytes() == other.read_bytes():
            same += 1
        else:
            differ += 1
            differing.append(f.stem)
    throughput_ratio = dps / ref_dps
    latency_ratio = statistics.median(ratios) if ratios else None
    overhead = max(1 / throughput_ratio - 1, (latency_ratio or 1.0) - 1)
    return {
        "run": str(run),
        "reference": str(ref),
        "documents_per_second": dps,
        "reference_documents_per_second": ref_dps,
        "throughput_ratio": throughput_ratio,
        "window_requests_compared": len(ratios),
        "window_latency_ratio_median": latency_ratio,
        "overhead": overhead,
        "max_overhead": max_overhead,
        "overhead_above_limit": overhead > max_overhead,
        "answers_equal": same,
        "answers_differ": differ,
        "differing_sheets": differing,
        "trace_commands_ok": all(e["returncode"] == 0 for e in events.values())
        and len(events) == 2,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--max-overhead", type=float, default=0.10)
    args = p.parse_args(argv)
    out = args.run / "compare.json"
    if out.exists():
        print(f"error: {out} exists")
        return 2
    result = compare(args.run, args.reference, args.max_overhead)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
