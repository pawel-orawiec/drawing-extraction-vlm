"""P1.4 unit-economics arithmetic on fixed inputs (spec P1.4)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from drawing_extraction.economics import HOURS_PER_YEAR, Local, api_cost, local_cost, mean_power


def test_local_cost_by_hand() -> None:
    p = Local(
        sheets_per_s=1.0,
        board_w=300.0,
        rest_w=100.0,
        psu_efficiency=0.8,
        usd_per_kwh=0.2,
        gpu_price_usd=1000.0,
        life_years=1.0,
        busy_fraction=1.0,
    )
    c = local_cost(3600, p)  # one hour
    assert c["hours"] == pytest.approx(1.0)
    assert c["kwh"] == pytest.approx(0.5)  # 400 W / 0.8
    assert c["electricity_usd"] == pytest.approx(0.1)
    assert c["electricity_board_only_usd"] == pytest.approx(0.06)
    assert c["write_off_usd"] == pytest.approx(1000.0 / HOURS_PER_YEAR)
    assert c["total_usd"] == pytest.approx(0.1 + 1000.0 / HOURS_PER_YEAR)


def test_api_cost_by_hand() -> None:
    model = {
        "image_tokens": 1000,
        "input_usd_per_mtok": 2.0,
        "output_usd_per_mtok": 10.0,
        "batch_discount": 0.5,
    }
    c = api_cost(1000, model, text_tokens=500, output_tokens=200)
    assert c["input_tokens_per_sheet"] == 1500
    assert c["standard_usd"] == pytest.approx(1000 * (1500 * 2 + 200 * 10) / 1e6)  # 5.0
    assert c["batch_usd"] == pytest.approx(2.5)


def test_mean_power_uses_only_the_window() -> None:
    def row(s: float, w: float) -> str:
        local = timezone(timedelta(hours=1))
        t = datetime.fromtimestamp(1_800_000_000 + s, UTC).astimezone(local)
        return f"{t.strftime('%Y/%m/%d %H:%M:%S.%f')[:-3]}, {w}, 90, 1695, 60"

    rows = [row(i * 0.2, 30.0) for i in range(10)]  # idle, before the window
    rows += [row(10 + i * 0.2, 300.0 + (i % 2) * 20) for i in range(50)]
    rows += [row(30, 999.0)]  # after the window
    p = mean_power("\n".join(rows), 1_800_000_010, 1_800_000_020, 3600)
    assert p["samples"] == 50
    assert p["mean_w"] == pytest.approx(310.0)
    assert p["idle_mean_w"] == pytest.approx(30.0)
    with pytest.raises(ValueError, match="samples"):
        mean_power("\n".join(rows), 1_900_000_000, 1_900_000_001, 3600)


def test_mean_power_wrong_offset_misses_the_window() -> None:
    t = datetime.fromtimestamp(1_800_000_000, UTC).astimezone(timezone(timedelta(hours=1)))
    rows = [
        f"{(t + timedelta(seconds=i)).strftime('%Y/%m/%d %H:%M:%S.%f')[:-3]}, 300, 90, 1, 1"
        for i in range(20)
    ]
    assert mean_power("\n".join(rows), 1_800_000_000, 1_800_000_019, 3600)["samples"] == 20
    with pytest.raises(ValueError):
        mean_power("\n".join(rows), 1_800_000_000, 1_800_000_019, 0)
