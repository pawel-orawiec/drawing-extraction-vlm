"""P2.2b phase 3: encoder kernel time per call, baseline trace vs kernel trace (gate point 2).

Usage: python scripts/p2_2_encoder.py BASE.sqlite NEW.sqlite OUT.json
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from drawing_extraction.engine.encoder_kernels import breakdown, compare
from drawing_extraction.engine.nsys_audit import load_trace


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str]) -> int:
    base, new, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    if out.exists():
        print(f"error: {out} exists")
        return 2
    b, n = breakdown(load_trace(base)), breakdown(load_trace(new))
    speedup = compare(b, n, ["attention", "total"])
    result = {
        "spec": "docs/specs/p2-2-gpu-kernels.md",
        "brief": "p2-2b-kernel",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "platform": "rtx3090_server",
        "command": ["scripts/p2_2_encoder.py", *argv],
        "attribution": "kernels launched inside EncoderRunner.execute_mm_encoder, summed per call",
        "baseline": {"trace": str(base), "sha256": _sha(base), **b},
        "kernel": {"trace": str(new), "sha256": _sha(new), **n},
        "speedup_base_over_kernel": speedup,
        "gate_point_2_attention_at_least_1_5x": speedup["attention"] >= 1.5,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    for k in ("baseline", "kernel"):
        print(
            k,
            result[k]["encoder_calls"],
            {g: round(v, 1) for g, v in result[k]["ms_per_call_mean"].items()},
        )
    print("speed-up", speedup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
