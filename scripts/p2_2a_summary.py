# ruff: noqa: RUF001  (multiplication signs in the Markdown output)
"""P2.2a summary: gate points 1-2 and the counted GPU-side bytes (gate point 3 open).

scripts/p2_2a_summary.py   (reads artifacts/p2.2/prep/, writes summary.{json,md} there)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

PREP = Path("artifacts/p2.2/prep")
P21_B8 = Path("artifacts/p2.1/prep-bench/vllm-b8/run.json")
TARGET_MS = 621.9 / 3  # spec: the P2.1 baseline over 3


def run(name: str | Path) -> dict[str, Any]:
    path = PREP / name / "run.json" if isinstance(name, str) else name
    return json.loads(path.read_text())  # type: ignore[no-any-return]


def ms(d: dict[str, Any], key: str = "p50") -> float:
    return round(d[key] * 1e3, 1)


def main() -> int:
    parity = json.loads((PREP / "parity.json").read_text())
    ktime = json.loads((PREP / "kernel-time.json").read_text())
    p21 = run(P21_B8)["summary"]["baseline_s1_s3"]
    rows = []
    for name, base in (
        ("gpu-b8", "vllm-b8"),
        ("gpu-b8-uint8", "vllm-b8"),
        ("gpu-b32", "vllm-b32"),
        ("gpu-b32-uint8", "vllm-b32"),
    ):
        r, b = run(name), run(base)
        s, bs = r["summary"], b["summary"]
        rows.append(
            {
                "run": name,
                "batch": r["batch"],
                "output_dtype": r["backend"]["output_dtype"],
                "decode_threads": r["backend"]["decode_threads"],
                "s1_s3_ms": {k: ms(s["baseline_s1_s3"], k) for k in ("p50", "p95", "p99")},
                "stages_p50_ms": {k: ms(v) for k, v in s["stages"].items()},
                "same_session_reference": base,
                "reference_s1_s3_p50_ms": ms(bs["baseline_s1_s3"]),
                "reference_stages_p50_ms": {k: ms(v) for k, v in bs["stages"].items()},
                "speedup_vs_same_session": round(
                    bs["baseline_s1_s3"]["p50"] / s["baseline_s1_s3"]["p50"], 2
                ),
                "git_commit": r["git_commit"],
                "git_dirty": r["git_dirty"],
                "platform": r["platform"],
            }
        )
    gate = next(r for r in rows if r["run"] == "gpu-b8")
    # counted from tensor sizes (bytes): per sheet, then for the batch of 8
    h, w = 1810, 2560
    patches, dim = 18240, 1536
    ref_h2d, ours_h2d, out_bf16 = patches * dim, h * w, patches * dim * 2
    counted = {
        "note": "counted from tensor sizes (minimum traffic), not measured; "
        "gate point 3 needs Nsight Compute (scripts/p2_2a_ncu.sh)",
        "per_sheet": {
            "reference": {"h2d": ref_h2d, "input_norm_read": ref_h2d, "input_norm_write": out_bf16},
            "ours": {"h2d": ours_h2d, "kernel_read_min": ours_h2d, "kernel_write": out_bf16},
        },
        "batch_8_total": {
            "reference": 8 * (2 * ref_h2d + out_bf16),
            "ours": 8 * (2 * ours_h2d + out_bf16),
        },
    }
    ncu_path = PREP / "ncu" / "summary.json"
    if ncu_path.exists():
        ncu = json.loads(ncu_path.read_text())
        gate3: dict[str, Any] = {
            "met": ncu["gate_point_3"],
            "status": "measured (ncu, artifacts/p2.2/prep/ncu/)",
            "gpu_side_mb": {
                m: round(v["gpu_side_bytes"] / 1e6, 1) for m, v in ncu["sides"].items()
            },
            "kernel_read_mb": {
                m: round(v["kernels_measured"]["read_bytes"] / 1e6, 1)
                for m, v in ncu["sides"].items()
            },
            "kernel_write_mb": {
                m: round(v["kernels_measured"]["write_bytes"] / 1e6, 1)
                for m, v in ncu["sides"].items()
            },
            "h2d_mb_counted": {
                m: round(v["h2d_bytes_counted"] / 1e6, 1) for m, v in ncu["sides"].items()
            },
            "reference_over_ours": round(ncu["reference_over_ours"], 2),
            "counted_minimum": counted,
        }
        g3 = gate3
        row3 = (
            f"| 3. DRAM traffic (ncu), 8 sheets | lower than the reference | "
            f"{g3['gpu_side_mb']['ours']} MB vs {g3['gpu_side_mb']['reference']} MB "
            f"({g3['reference_over_ours']}× lower; kernel reads "
            f"{g3['kernel_read_mb']['ours']} vs {g3['kernel_read_mb']['reference']} MB, "
            f"H2D {g3['h2d_mb_counted']['ours']} vs {g3['h2d_mb_counted']['reference']} MB) | "
            f"{'yes' if g3['met'] else 'no'} |"
        )
    else:
        gate3 = {"met": None, "status": "open: GPU counters are admin-only", **counted}
        row3 = (
            "| 3. DRAM traffic (ncu) | lower than the reference | open (counters admin-only); "
            f"counted minimum for 8 sheets: {counted['batch_8_total']['ours'] / 1e6:.0f} MB vs "
            f"{counted['batch_8_total']['reference'] / 1e6:.0f} MB | open |"
        )
    summary = {
        "kind": "p2.2a-summary",
        "spec": "docs/specs/p2-2-gpu-kernels.md",
        "split": "dev",
        "gate_point_1": {
            "met": parity["summary"]["gate_point_1"],
            "sheets": parity["summary"]["sheets"],
            "max_abs": parity["summary"]["max_abs"],
            "differing_elements": parity["summary"]["differing_elements"],
            "grid_equal": parity["summary"]["grid_equal"],
            "tokens_equal": parity["summary"]["tokens_equal"],
        },
        "gate_point_2": {
            "met": gate["s1_s3_ms"]["p50"] <= TARGET_MS,
            "target_p50_ms": round(TARGET_MS, 1),
            "p2_1_baseline_p50_ms": ms(p21),
            "b8_p50_ms": gate["s1_s3_ms"]["p50"],
            "speedup_vs_p2_1": round(p21["p50"] * 1e3 / gate["s1_s3_ms"]["p50"], 2),
        },
        "gate_point_3": gate3,
        "kernel_time_ms": {k: round(v["p50_ms"], 3) for k, v in ktime["timing"].items()},
        "runs": rows,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip(),
        "command": ["scripts/p2_2a_summary.py"],
    }
    (PREP / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    g1, g2 = summary["gate_point_1"], summary["gate_point_2"]
    lines = [
        "# P2.2a on `dev`: fused image preparation",
        "",
        f"Platform `{gate['platform']}`; spec `docs/specs/p2-2-gpu-kernels.md` (part A).",
        "",
        "| Gate point | Target | Result | Met |",
        "|---|---|---|---|",
        f"| 1. Parity, {g1['sheets']} sheets | max abs ≤ 1e-3, grid equal | max abs "
        f"{g1['max_abs']} (uint8 / BF16 / FP32), {g1['differing_elements']['uint8']} differing "
        f"elements, grid {g1['grid_equal']}/{g1['sheets']}, tokens {g1['tokens_equal']}/"
        f"{g1['sheets']} | {'yes' if g1['met'] else 'no'} |",
        f"| 2. B = 8, S1 + S2 + S3 p50 | ≤ {g2['target_p50_ms']} ms | {g2['b8_p50_ms']} ms "
        f"({g2['speedup_vs_p2_1']}× vs P2.1's {g2['p2_1_baseline_p50_ms']} ms) | "
        f"{'yes' if g2['met'] else 'no'} |",
        row3,
        "",
        "| Run | B | Output | S1-S3 p50 / p95 / p99 ms | decode | tiling | ipc | h2d |"
        " Same-session reference p50 | Speed-up |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        st, q = r["stages_p50_ms"], r["s1_s3_ms"]
        lines.append(
            f"| {r['run']} | {r['batch']} | {r['output_dtype']} | {q['p50']} / {q['p95']} / "
            f"{q['p99']} | {st['decode']} | {st['tiling']} | {st['ipc']} | {st['h2d']} | "
            f"{r['reference_s1_s3_p50_ms']} ({r['same_session_reference']}) | "
            f"{r['speedup_vs_same_session']}× |"
        )
    kt = summary["kernel_time_ms"]
    lines += [
        "",
        f"Kernel alone per sheet (CUDA events, p50): BF16 {kt['ours_bf16']} ms, uint8 "
        f"{kt['ours_uint8']} ms; vLLM's input norm on the served uint8 tensor "
        f"{kt['vllm_input_norm_bf16']} ms.",
        "",
    ]
    (PREP / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
