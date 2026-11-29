"""P2.1 probe (spec Method 1): N requests through the benchmark client inside a trace window.

Usage (inside `nsys launch --session-new=S ...`, with a vLLM server running):
  python scripts/p2_1_probe.py SESSION OUTPUT_PREFIX [N]
Sends one warm-up request, runs `nsys start`, sends N dev sheets (2560 px)
one by one with `VllmEngine.send`, runs `nsys stop`. Not a measurement.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from drawing_extraction.baseline import load_prompt
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.engine.serve_bench import VllmEngine


def main() -> int:
    session, prefix = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    sheets = sorted(Path("build/benchmarks/p1.0-dev/sheets").glob("*/sheet.png"))[: n + 1]
    pngs = [resize_long_side(p.read_bytes(), 2560) for p in sheets]
    engine, prompt = VllmEngine("http://127.0.0.1:8013"), load_prompt("extract-v3")
    engine.send(pngs[0], prompt)
    subprocess.run(["nsys", "start", f"--session={session}", "-o", prefix, "--export=sqlite",
                    "--sample=none", "--cpuctxsw=none"], check=True)  # fmt: skip
    for png in pngs[1:]:
        g = engine.send(png, prompt)
        print(f"prompt {g.prompt_tokens} output {g.output_tokens}")
    subprocess.run(["nsys", "stop", f"--session={session}"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
