"""Summary of the `test` runs (windows 2026-12-04 and 2026-12-05) and their gate verdicts.

Reads only scored artifacts (`metrics.json`, `run.json`) and writes
`artifacts/test/summary.json` and `artifacts/test/summary.md`. A run without
`metrics.json` is listed as missing, and a gate that needs it is "not decided".

Gates, as written in the specs:
- P1.2: frozen student critical F1 >= raw student + 0.20 (absolute) and
  >= 0.97 x teacher (within 3 % of the teacher).
- P1.3 accuracy: (E0 - E2) / E0 critical F1 at C = 32 < 1.0 %.
- P2.2b accuracy: critical-F1 change of E2 + INT8 attention against E2 on test,
  reported (no threshold of its own; the dev change was 0.000).
- 4B comparison (P1.2 decision 2026-11-28, no threshold): the gain of the
  fine-tuned 4B over the raw 4B, and of the frozen 2B student over the raw 4B.
- P1.2r (no threshold; chosen on `dev`, prompted by `test` results): candidate
  (a) against the frozen student, overall, synthetic and human.

Usage: uv run python scripts/test_summary.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path("artifacts/test")
RUNS = {
    "teacher": "artifacts/p1.1/test/qwen3.8-27b-q4/3307",
    "raw-2b": "artifacts/p1.1/test/qwen3.5-2b/2560",
    "student-2b": "artifacts/p1.2/test/qwen3.5-2b-r1-merged/2560",
    "raw-4b": "artifacts/p1.1/test/qwen3.5-4b/2560",
    "raw-9b": "artifacts/p1.1/test/qwen3.5-9b/2560",
    "student-4b": "artifacts/p1.2/test/qwen3.5-4b-r1-merged/2560",
    "e0-c32": "artifacts/p1.3/test/e0-torch-bf16/2b/c32",
    "e2-c32": "artifacts/p1.3/test/e2-vllm-w4a16/2b/c32",
    "int8-c1": "artifacts/p2.2/test/int8-c1",
    "int8-c32": "artifacts/p2.2/test/int8-c32",
    "cand-a-2b": "artifacts/p1.2r/test/cand-a",
}
LABELS = {
    "teacher": "Teacher qwen3.8:27b Q4 (ollama, 3307 px requested)",
    "raw-2b": "Raw Qwen3.5-2B BF16, 2560 px",
    "student-2b": "Frozen student: 2B + run-1 LoRA merged, BF16",
    "raw-4b": "Raw Qwen3.5-4B BF16, 2560 px",
    "raw-9b": "Raw Qwen3.5-9B BF16, 2560 px",
    "student-4b": "Comparison: 4B + run-1 LoRA merged, BF16",
    "e0-c32": "P1.3 E0: PyTorch BF16, batched, C = 32",
    "e2-c32": "P1.3 E2: vLLM W4A16, C = 32",
    "int8-c1": "P2.2b: E2 + INT8 vision attention, C = 1",
    "int8-c32": "P2.2b: E2 + INT8 vision attention, C = 32",
    "cand-a-2b": "P1.2r candidate (a): 2B + mixed-template LoRA merged, BF16",
}
KEYS = ("critical.f1", "schema_validity_rate", "absent_field_fpr", "tolerance_fit.f1")


def _metrics(block: dict[str, Any]) -> dict[str, Any]:
    m = block["metrics"]
    out: dict[str, Any] = {k: m.get(k) for k in KEYS}
    out["critical.f1_ci95"] = block.get("ci95", {}).get("critical.f1")
    out["n_sheets"] = block.get("n_sheets")
    return out


def truncated(d: Path, run: dict[str, Any]) -> dict[str, Any]:
    """Scored answers cut off at the token limit (owner, 2026-12-05: keep the count).

    `drawing-predict` runs flag each sheet in `sheets.jsonl`; `drawing-serve-bench`
    runs list the sheets whose scored answer was cut off in `run.json`. The source
    (synthetic or human) of each sheet comes from the evaluator's `per_sheet.jsonl`.
    """
    if (d / "sheets.jsonl").is_file():
        rows = [json.loads(x) for x in (d / "sheets.jsonl").read_text().splitlines()]
        cut = sorted(r["sheet_id"] for r in rows if r.get("truncated"))
    elif "truncated_sheets" in run.get("summary", {}):
        cut = sorted(run["summary"]["truncated_sheets"])
    else:
        return {"n": None, "by_source": {}, "sheets": []}
    source: dict[str, str] = {}
    if (d / "per_sheet.jsonl").is_file():
        for line in (d / "per_sheet.jsonl").read_text().splitlines():
            row = json.loads(line)
            source[row["sheet_id"]] = row.get("source", "unknown")
    by_source: dict[str, int] = {}
    for sid in cut:
        key = source.get(sid, "unknown")
        by_source[key] = by_source.get(key, 0) + 1
    return {"n": len(cut), "by_source": dict(sorted(by_source.items())), "sheets": cut}


def load(path: str) -> dict[str, Any] | None:
    d = Path(path)
    if not (d / "metrics.json").is_file():
        return None
    m = json.loads((d / "metrics.json").read_text())
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").is_file() else {}
    by_source = m.get("breakdowns", {}).get("source", {})
    return {
        "dir": path,
        "benchmark_version": m.get("benchmark_version"),
        "evaluator_version": m.get("evaluator_version"),
        "git_commit": run.get("git_commit"),
        "platform": run.get("platform"),
        "overall": _metrics(m["overall"]),
        "by_source": {k: _metrics(v) for k, v in sorted(by_source.items())},
        "documents_per_second": run.get("summary", {}).get("documents_per_second"),
        "truncated": truncated(d, run),
    }


def f1(r: dict[str, Any] | None, source: str | None = None) -> float | None:
    if r is None:
        return None
    block = r["overall"] if source is None else r["by_source"].get(source)
    return None if block is None else block["critical.f1"]


def gates(runs: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    s, raw, t = f1(runs["student-2b"]), f1(runs["raw-2b"]), f1(runs["teacher"])
    if s is None or raw is None or t is None:
        out["P1.2"] = {"decided": False}
    else:
        gain, floor = s - raw, 0.97 * t
        out["P1.2"] = {
            "decided": True,
            "gain_over_raw_pp": 100 * gain,
            "gain_pass": gain >= 0.20,
            "student_over_teacher": s / t,
            "teacher_floor": floor,
            "teacher_pass": s >= floor,
            "pass": gain >= 0.20 and s >= floor,
        }
    raw4, s4 = f1(runs["raw-4b"]), f1(runs["student-4b"])
    out["4B"] = {
        "student_4b_over_raw_4b_pp": None if s4 is None or raw4 is None else 100 * (s4 - raw4),
        "student_2b_over_raw_4b_pp": None if s is None or raw4 is None else 100 * (s - raw4),
        "student_2b_minus_student_4b_pp": None if s is None or s4 is None else 100 * (s - s4),
    }
    e0, e2 = f1(runs["e0-c32"]), f1(runs["e2-c32"])
    if e0 is None or e2 is None:
        out["P1.3_accuracy"] = {"decided": False}
    else:
        loss = (e0 - e2) / e0
        out["P1.3_accuracy"] = {"decided": True, "loss_rel": loss, "pass": loss < 0.01}
    for c in ("1", "32"):
        i8 = f1(runs[f"int8-c{c}"])
        out[f"P2.2b_c{c}"] = (
            {"decided": False}
            if i8 is None or e2 is None
            else {"decided": True, "int8": i8, "e2_c32": e2, "change": i8 - e2}
        )
    a = runs.get("cand-a-2b")
    out["P1.2r"] = (
        {"decided": False}
        if a is None or s is None
        else {
            "decided": True,
            **{
                f"{k}_pp": 100 * (va - vs)
                for k, va, vs in (
                    ("overall", f1(a), s),
                    ("synthetic", f1(a, "synthetic"), f1(runs["student-2b"], "synthetic")),
                    ("human", f1(a, "human"), f1(runs["student-2b"], "human")),
                )
                if va is not None and vs is not None
            },
        }
    )
    return out


def fmt(v: Any, spec: str = ".4f") -> str:
    return "—" if v is None else format(v, spec)


def cut_cell(t: dict[str, Any]) -> str:
    if t["n"] is None:
        return "—"
    b = t["by_source"]
    return f"{t['n']} ({b.get('synthetic', 0)} / {b.get('human', 0)})"


def markdown(runs: dict[str, dict[str, Any] | None], g: dict[str, Any]) -> str:
    lines = [
        "# Test results (windows 2026-12-04 and 2026-12-05; P1.2r 2026-12-08)",
        "",
        "Generated by `scripts/test_summary.py` from the scored artifacts. Benchmark",
        "`p1.0-synthetic-v1+p1.0-human-v1`, `test` split (480 synthetic + 60 human",
        "sheets), each configuration scored once. Critical F1 with its cluster-bootstrap",
        '95 % interval. "Cut off": scored answers that hit the 4096-token limit',
        "(counted as wrong unless they still parse).",
        "",
        "| Configuration | Critical F1 [95 % CI] | Synthetic | Human | Schema valid | FPR "
        "| Cut off (synthetic / human) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in runs.items():
        if r is None:
            lines.append(f"| {LABELS[name]} | not scored | | | | | |")
            continue
        o, ci = r["overall"], r["overall"]["critical.f1_ci95"] or {}
        lines.append(
            f"| {LABELS[name]} | {fmt(o['critical.f1'])} [{fmt(ci.get('low'), '.3f')}, "
            f"{fmt(ci.get('high'), '.3f')}] | {fmt(f1(r, 'synthetic'))} | {fmt(f1(r, 'human'))} "
            f"| {fmt(o['schema_validity_rate'], '.3f')} | {fmt(o['absent_field_fpr'], '.3f')} "
            f"| {cut_cell(r['truncated'])} |"
        )
    lines += ["", "## Gates", ""]
    p12 = g["P1.2"]
    if p12["decided"]:
        lines.append(
            f"- **P1.2** {'met' if p12['pass'] else 'missed'}: gain over the raw 2B "
            f"{p12['gain_over_raw_pp']:+.1f} pp (needs +20); student / teacher "
            f"{p12['student_over_teacher']:.3f} (needs ≥ 0.97)."
        )
    else:
        lines.append("- **P1.2** not decided yet (a run is missing).")
    b4 = g["4B"]

    def pp(v: float | None) -> str:
        return "not scored yet" if v is None else f"{v:+.1f} pp"

    lines.append(
        f"- **4B comparison** (no threshold): fine-tuned 4B over the raw 4B "
        f"{pp(b4['student_4b_over_raw_4b_pp'])}; frozen 2B student over the raw 4B "
        f"{pp(b4['student_2b_over_raw_4b_pp'])}; frozen 2B student minus fine-tuned 4B "
        f"{pp(b4['student_2b_minus_student_4b_pp'])}."
    )
    p13 = g["P1.3_accuracy"]
    lines.append(
        f"- **P1.3 accuracy** {'met' if p13['pass'] else 'missed'}: E2 vs E0 at C = 32 "
        f"loses {100 * p13['loss_rel']:.2f} % (needs < 1.0 %). Throughput and VRAM stay "
        "missed (owner, 2026-11-29)."
        if p13["decided"]
        else "- **P1.3 accuracy** not decided yet (see the P1.3 decision log)."
    )
    for c in ("1", "32"):
        p = g[f"P2.2b_c{c}"]
        lines.append(
            f"- **P2.2b, C = {c}**: critical F1 {p['int8']:.4f} vs E2 {p['e2_c32']:.4f} "
            f"(change {p['change']:+.4f})."
            if p["decided"]
            else f"- **P2.2b, C = {c}** not decided yet (see the P2.2 decision log)."
        )
    r2 = g["P1.2r"]
    lines.append(
        f"- **P1.2r candidate (a)** minus the frozen student (no threshold): overall "
        f"{r2['overall_pp']:+.1f} pp, synthetic {r2['synthetic_pp']:+.1f} pp, human "
        f"{r2['human_pp']:+.1f} pp. Chosen on `dev`; the work was prompted by `test` "
        "results (spec P1.2r)."
        if r2["decided"]
        else "- **P1.2r candidate (a)** not scored yet."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    runs = {name: load(path) for name, path in RUNS.items()}
    g = gates(runs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"runs": runs, "gates": g}, indent=1) + "\n")
    (OUT / "summary.md").write_text(markdown(runs, g))
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
