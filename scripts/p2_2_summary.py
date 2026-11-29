"""P2.2b phase 4: INT8-kernel runs against P1.3 E2 (gate points 3 and 4).

Usage: python scripts/p2_2_summary.py OUT_DIR
Reads artifacts/p1.3/e2-vllm-w4a16/2b/c{1,32} and artifacts/p2.2/kernel/int8-c{1,32}
(plus fa-c1, the plugin passthrough); writes OUT_DIR/summary.{json,md}.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

P13 = Path("artifacts/p1.3/e2-vllm-w4a16/2b")
P22 = Path("artifacts/p2.2/kernel")
LIMIT = 0.01  # gate point 3: critical F1 loss below 1.0 % relative to E2


def load(d: Path) -> dict[str, Any]:
    run = json.loads((d / "run.json").read_text())
    m = json.loads((d / "metrics.json").read_text())["overall"]
    s = run["summary"]
    return {
        "dir": str(d),
        "documents_per_second": s["documents_per_second"],
        "p50_s": s["seconds_per_request"]["p50"],
        "p99_s": s["seconds_per_request"]["p99"],
        "peak_vram_mib": s["peak_vram_mib"],
        "critical_f1": m["metrics"]["critical.f1"],
        "critical_f1_ci95": m["ci95"].get("critical.f1"),
        "schema_validity_rate": m["metrics"]["schema_validity_rate"],
        "absent_field_fpr": m["metrics"]["absent_field_fpr"],
        "tolerance_fit_f1": m["metrics"]["tolerance_fit.f1"],
        "git_commit": run["git_commit"],
        "platform": run["platform"],
    }


def same_answers(a: Path, b: Path) -> int:
    return sum(
        1
        for f in (a / "raw").glob("*.txt")
        if (b / "raw" / f.name).exists() and f.read_bytes() == (b / "raw" / f.name).read_bytes()
    )


def summarize() -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for c in (1, 32):
        ref, new = load(P13 / f"c{c}"), load(P22 / f"int8-c{c}")
        change = new["critical_f1"] / ref["critical_f1"] - 1
        rows[f"c{c}"] = {
            "e2_p1_3": ref,
            "e2_int8": new,
            "critical_f1_relative_change": change,
            "gate_point_3_met": change > -LIMIT,
            "documents_per_second_ratio": new["documents_per_second"] / ref["documents_per_second"],
            "answers_equal_to_p1_3": same_answers(P22 / f"int8-c{c}", P13 / f"c{c}"),
        }
    fa = P22 / "fa-c1"
    return {
        "spec": "docs/specs/p2-2-gpu-kernels.md",
        "brief": "p2-2b-kernel",
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "platform": "rtx3090_server",
        "command": ["scripts/p2_2_summary.py", *sys.argv[1:]],
        "split": "dev",
        "limit_relative_f1_loss": LIMIT,
        "runs": rows,
        "plugin_passthrough_c1": load(fa) if (fa / "metrics.json").exists() else None,
    }


def markdown(s: dict[str, Any]) -> str:
    out = [
        "# P2.2b: INT8 vision attention vs P1.3 E2 (dev, 200 sheets)",
        "",
        "| C | run | docs/s | p50 s | p99 s | critical F1 (95 % CI) | validity | absent FPR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c, r in s["runs"].items():
        for name in ("e2_p1_3", "e2_int8"):
            x = r[name]
            ci = x["critical_f1_ci95"]
            ci_s = f" ({ci['low']:.4f}-{ci['high']:.4f})" if ci else ""
            out.append(
                f"| {c[1:]} | {name} | {x['documents_per_second']:.3f} | {x['p50_s']:.2f} | "
                f"{x['p99_s']:.2f} | {x['critical_f1']:.4f}{ci_s} | "
                f"{x['schema_validity_rate']:.3f} | {x['absent_field_fpr']:.4f} |"
            )
    out += [
        "",
        "| C | F1 change (relative) | gate 3 (> -1.0 %) | docs/s ratio | answers equal |",
        "|---|---|---|---|---|",
    ]
    for c, r in s["runs"].items():
        out.append(
            f"| {c[1:]} | {r['critical_f1_relative_change'] * 100:+.2f} % | "
            f"{'met' if r['gate_point_3_met'] else 'missed'} | "
            f"{r['documents_per_second_ratio']:.3f} | {r['answers_equal_to_p1_3']}/200 |"
        )
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    out = Path(argv[0])
    if (out / "summary.json").exists():
        print(f"error: {out}/summary.json exists")
        return 2
    s = summarize()
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    (out / "summary.md").write_text(markdown(s))
    print(markdown(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
