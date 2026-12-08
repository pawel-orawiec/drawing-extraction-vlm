"""Every number in the README's result tables comes from a committed artifact (spec P1.4)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()

TEST_ROWS = {
    "Teacher: Qwen3.8 27B Q4 (ollama)": "teacher",
    "Raw Qwen3.5-2B": "raw-2b",
    "Raw Qwen3.5-9B": "raw-9b",
    "Student: 2B + LoRA, merged, BF16": "student-2b",
    "Student served: vLLM W4A16, C = 32 (E2)": "e2-c32",
    "E2 + INT8 vision attention, C = 32": "int8-c32",
}

TIMES = "W4A16 reached 1.97\N{MULTIPLICATION SIGN}"

SPEED_ROWS = {
    ("E0: PyTorch BF16", "32"): "artifacts/p1.3/e0-torch-bf16/2b/c32",
    ("E2: vLLM W4A16", "1"): "artifacts/p1.3/e2-vllm-w4a16/2b/c1",
    ("E2: vLLM W4A16", "32"): "artifacts/p1.3/e2-vllm-w4a16/2b/c32",
    ("E2 + INT8 vision attention", "32"): "artifacts/p2.2/kernel/int8-c32",
}


def table(heading: str) -> list[list[str]]:
    """Rows (cells) of the first Markdown table after `heading`."""
    text = README.split(heading, 1)[1]
    rows = []
    for line in text.splitlines():
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
        elif rows:
            break
    return rows[2:]  # header and separator


def test_test_table_matches_summary() -> None:
    runs = json.loads((ROOT / "artifacts/test/summary.json").read_text())["runs"]
    rows = table("## Results on `test`")
    assert {r[0] for r in rows} == set(TEST_ROWS)
    for label, overall, synthetic, human in rows:
        run = runs[TEST_ROWS[label]]
        assert overall == f"{run['overall']['critical.f1']:.3f}", label
        assert synthetic == f"{run['by_source']['synthetic']['critical.f1']:.3f}", label
        assert human == f"{run['by_source']['human']['critical.f1']:.3f}", label


def _run(path: str) -> dict[str, Any]:
    run: dict[str, Any] = json.loads((ROOT / path / "run.json").read_text())
    return run


def test_speed_table_matches_runs() -> None:
    rows = table("### Speed and memory on `dev`")
    assert {(r[0], r[1]) for r in rows} == set(SPEED_ROWS)
    for engine, c, docs, p50, vram in rows:
        s = _run(SPEED_ROWS[(engine, c)])["summary"]
        assert docs == f"{s['documents_per_second']:.3f}", engine
        assert p50 == f"{s['seconds_per_request']['p50']:.2f}", engine
        if vram != "\N{EN DASH}":
            assert vram == str(s["peak_vram_mib"]), engine


@pytest.mark.parametrize(
    "text",
    [
        "W4A16 reached 1.97\N{MULTIPLICATION SIGN}",
        "and 25.8 %",
        "costs 0.33 % of F1",
        "0.987 of the 27B teacher",
    ],
)
def test_quoted_gate_values(text: str) -> None:
    summary = json.loads((ROOT / "artifacts/test/summary.json").read_text())
    runs = summary["runs"]
    e0 = _run(SPEED_ROWS[("E0: PyTorch BF16", "32")])["summary"]
    e2 = _run(SPEED_ROWS[("E2: vLLM W4A16", "32")])["summary"]
    e0_c1 = _run("artifacts/p1.3/e0-torch-bf16/2b/c1")["summary"]
    e2_c1 = _run(SPEED_ROWS[("E2: vLLM W4A16", "1")])["summary"]
    f1 = {k: v["overall"]["critical.f1"] for k, v in runs.items()}
    expected = {
        TIMES: f"{e2['documents_per_second'] / e0['documents_per_second']:.2f}",
        "and 25.8 %": f"{100 * (1 - e2_c1['peak_vram_mib'] / e0_c1['peak_vram_mib']):.1f}",
        "costs 0.33 % of F1": f"{100 * (1 - f1['e2-c32'] / f1['e0-c32']):.2f}",
        "0.987 of the 27B teacher": f"{f1['student-2b'] / f1['teacher']:.3f}",
    }[text]
    assert text in README
    assert expected in text


def test_unit_economics_numbers() -> None:
    path = ROOT / "artifacts/p1.4/unit-economics.json"
    result = json.loads(path.read_text())
    section = README.split("## Cost per 100,000 sheets", 1)[1].split("\n## ", 1)[0]
    found = set(re.findall(r"\$[\d,]+(?:\.\d+)?", section))
    allowed = {f"${v['cost']['total_usd']:,.0f}" for v in result["local"].values()}
    allowed |= {f"${v['cost']['electricity_usd']:,.0f}" for v in result["local"].values()}
    for a in result["api"]:
        allowed |= {f"${a['cost']['standard_usd']:,.0f}", f"${a['cost']['batch_usd']:,.0f}"}
    allowed |= {f"${p:,}" for p in (1499,)}
    assert found, "no dollar amounts in the cost section"
    assert found <= allowed, found - allowed
