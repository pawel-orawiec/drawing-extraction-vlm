"""DRAM bytes per kernel from an Nsight Compute CSV export (spec P2.2 part A, gate point 3).

`ncu --csv --metrics dram__bytes_read.sum,dram__bytes_write.sum ...` prints
one row per kernel and metric with the columns "Kernel Name", "Metric Name",
"Metric Unit" and "Metric Value". Units are scaled to bytes here. Host-to-
device copies are not kernels and do not appear; their bytes are counted from
the tensor sizes by the caller and kept separate.
"""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from typing import Any

METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum")
_UNITS = {
    "byte": 1,
    "kbyte": 1e3,
    "mbyte": 1e6,
    "gbyte": 1e9,
    "tbyte": 1e12,
    "kibyte": 2**10,
    "mibyte": 2**20,
    "gibyte": 2**30,
}


class NcuReportError(ValueError):
    pass


def _bytes(value: str, unit: str) -> float:
    scale = _UNITS.get(unit.strip().lower())
    if scale is None:
        raise NcuReportError(f"unknown byte unit {unit!r}")
    return float(value.replace(",", "")) * scale


def parse(text: str) -> list[dict[str, Any]]:
    """Rows of (launch id, kernel, metric, bytes) for the DRAM metrics."""
    start = text.find('"ID"')
    if start < 0:
        raise NcuReportError("no CSV header with an ID column (were the counters readable?)")
    rows = []
    for rec in csv.DictReader(io.StringIO(text[start:])):
        metric = rec.get("Metric Name", "")
        if metric not in METRICS:
            continue
        rows.append(
            {
                "id": int(rec["ID"]),
                "kernel": rec["Kernel Name"],
                "metric": metric,
                "bytes": _bytes(rec["Metric Value"], rec["Metric Unit"]),
            }
        )
    if not rows:
        raise NcuReportError("no DRAM byte metrics in the export")
    return rows


def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Read and write bytes summed over all launches, and per kernel name."""
    per_kernel: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(METRICS, 0.0))
    launches: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        per_kernel[r["kernel"]][r["metric"]] += r["bytes"]
        launches[r["kernel"]].add(r["id"])
    read = sum(k["dram__bytes_read.sum"] for k in per_kernel.values())
    write = sum(k["dram__bytes_write.sum"] for k in per_kernel.values())
    return {
        "read_bytes": read,
        "write_bytes": write,
        "total_bytes": read + write,
        "kernels": {
            name: {"launches": len(launches[name]), **vals} for name, vals in per_kernel.items()
        },
    }
