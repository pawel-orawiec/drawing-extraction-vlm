"""P2.1 probe (spec Method 1): N requests through the benchmark client inside a trace window.

Usage (inside `nsys launch --session-new=S ...`):
  python scripts/p2_1_probe.py SESSION OUTPUT_PREFIX [N] [TORCH_CHECKPOINT]
Sends one warm-up request, runs `nsys start`, sends N dev sheets (2560 px)
one by one, runs `nsys stop`. Without TORCH_CHECKPOINT it uses
`VllmEngine.send` against the running server; with it, E0's
`TorchBatchEngine` in this process (configuration C). Not a measurement.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from drawing_extraction.baseline import load_prompt
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.engine.serve_bench import Engine, VllmEngine


def main() -> int:
    session, prefix = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    sheets = sorted(Path("build/benchmarks/p1.0-dev/sheets").glob("*/sheet.png"))[: n + 1]
    pngs = [resize_long_side(p.read_bytes(), 2560) for p in sheets]
    prompt = load_prompt("extract-v3")
    engine: Engine
    if len(sys.argv) > 4:
        from drawing_extraction.baseline.backends import TransformersBackend
        from drawing_extraction.engine.serve_bench import TorchBatchEngine

        engine = TorchBatchEngine(TransformersBackend(sys.argv[4]), max_batch=1)
    else:
        engine = VllmEngine("http://127.0.0.1:8013")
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
