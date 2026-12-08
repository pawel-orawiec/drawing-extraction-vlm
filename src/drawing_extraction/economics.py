"""Unit economics: cost per N sheets on the local RTX 3090 against frontier APIs (spec P1.4).

Pure arithmetic on explicit inputs; `scripts/p1_4_unit_economics.py` reads the inputs
(`docs/p1.4/unit-economics-inputs.json`) and the committed measurements, and writes
`artifacts/p1.4/unit-economics.{json,md}`.

Local cost of N sheets at throughput T sheets/s:
    hours        = N / T / 3600
    energy_kwh   = hours * (board_w + rest_w) / psu_efficiency / 1000
    electricity  = energy_kwh * price_per_kwh
    write_off    = hours * gpu_price / (life_years * 8766 h * busy_fraction)

API cost of N sheets:
    input_tok    = image_tokens + text_prompt_tokens
    cost         = N * (input_tok * in_price + output_tokens * out_price) / 1e6
    batch        = cost * (1 - batch_discount)
"""

from __future__ import annotations

import csv
import io
import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

HOURS_PER_YEAR = 8766.0  # 365.25 days


@dataclass(frozen=True)
class Local:
    sheets_per_s: float
    board_w: float
    rest_w: float
    psu_efficiency: float
    usd_per_kwh: float
    gpu_price_usd: float
    life_years: float
    busy_fraction: float


def local_cost(n: int, p: Local) -> dict[str, float]:
    hours = n / p.sheets_per_s / 3600
    kwh = hours * (p.board_w + p.rest_w) / p.psu_efficiency / 1000
    electricity = kwh * p.usd_per_kwh
    write_off = hours * p.gpu_price_usd / (p.life_years * HOURS_PER_YEAR * p.busy_fraction)
    board_only = hours * p.board_w / 1000 * p.usd_per_kwh
    return {
        "hours": hours,
        "kwh": kwh,
        "electricity_usd": electricity,
        "electricity_board_only_usd": board_only,
        "write_off_usd": write_off,
        "total_usd": electricity + write_off,
    }


def api_cost(
    n: int, model: Mapping[str, Any], text_tokens: int, output_tokens: int
) -> dict[str, Any]:
    input_tokens = int(model["image_tokens"]) + text_tokens
    cost = (
        n
        * (
            input_tokens * model["input_usd_per_mtok"]
            + output_tokens * model["output_usd_per_mtok"]
        )
        / 1e6
    )
    return {
        "input_tokens_per_sheet": input_tokens,
        "output_tokens_per_sheet": output_tokens,
        "standard_usd": cost,
        "batch_usd": cost * (1 - float(model.get("batch_discount") or 0)),
    }


def mean_power(
    csv_text: str, start_unix: float, end_unix: float, utc_offset_s: int
) -> dict[str, float]:
    """Board power (W) of `nvidia-smi --format=csv,noheader,nounits` rows inside a window.

    Rows: `timestamp, power.draw, utilization.gpu, clocks.sm, temperature.gpu`, the
    timestamp in the host's local time (`YYYY/MM/DD HH:MM:SS.mmm`, UTC + `utc_offset_s`).
    """
    tz = timezone(timedelta(seconds=utc_offset_s))
    inside, idle = [], []
    for row in csv.reader(io.StringIO(csv_text)):
        if len(row) < 2 or not row[1].strip():
            continue
        t = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
        w = float(row[1])
        if start_unix <= t <= end_unix:
            inside.append(w)
        elif t < start_unix:
            idle.append(w)
    if len(inside) < 10:
        raise ValueError(f"only {len(inside)} power samples in the window")
    inside_sorted = sorted(inside)
    return {
        "samples": len(inside),
        "mean_w": statistics.fmean(inside),
        "median_w": statistics.median(inside),
        "p95_w": inside_sorted[min(len(inside) - 1, int(0.95 * len(inside)))],
        "idle_mean_w": statistics.fmean(idle) if idle else float("nan"),
    }
