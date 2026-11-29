"""P2.2a: GPU time of the fused kernel alone, for one `dev` sheet (rule 1).

CUDA events, 20 warmup + 200 timed calls, p50/p95/p99 in ms, for
`prepare_pixels` in BF16 and uint8, and vLLM's input norm on the served uint8
`pixel_values` (the only GPU work of the reference path besides the copy).

  PYTHONPATH=src VLLM_PYTHON scripts/p2_2a_kernel_time.py REF_DIR OUT.json
"""

from __future__ import annotations

import base64
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.engine.prep_backends import decode_gray
from drawing_extraction.evaluate import load_benchmark
from drawing_extraction.kernels.image_prep import norm_params, prepare_pixels

sys.path.insert(0, str(Path(__file__).parent))
from p2_2a_parity import provenance

BENCH = Path("build/benchmarks/p1.0-dev")
WARMUP, TIMED = 20, 200


def timed(fn: Callable[[], Any]) -> dict[str, float]:
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(TIMED):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    q = np.percentile(times, [50, 95, 99])
    return {"p50_ms": q[0], "p95_ms": q[1], "p99_ms": q[2], "warmup": WARMUP, "timed": TIMED}


def main(argv: list[str]) -> int:
    ref_dir, out = Path(argv[0]), Path(argv[1])
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    from vllm.model_executor.layers.fusion.mm_input_norm import fused_mm_input_norm_triton

    sid = load_benchmark(BENCH, split="dev").sheets[0].sheet_id
    png = resize_long_side((BENCH / "sheets" / sid / "sheet.png").read_bytes(), 2560)
    gray = torch.from_numpy(decode_gray(base64.b64encode(png).decode()).copy()).cuda()
    served = torch.from_numpy(np.load(ref_dir / f"{sid}.npz")["pixel_values"]).cuda()
    weight, bias = norm_params("cuda")
    y = torch.empty(served.shape, dtype=torch.bfloat16, device="cuda")

    def vllm_norm() -> None:
        fused_mm_input_norm_triton(
            served.view(served.shape[0], 3, -1), y.view(y.shape[0], 3, -1), weight, bias
        )

    result = {
        "kind": "p2.2a-kernel-time",
        "spec": "docs/specs/p2-2-gpu-kernels.md",
        "sheet_id": sid,
        "input_shape": list(gray.shape),
        "output_shape": list(served.shape),
        "timing": {
            "ours_bf16": timed(lambda: prepare_pixels(gray, torch.bfloat16)),
            "ours_uint8": timed(lambda: prepare_pixels(gray, torch.uint8)),
            "vllm_input_norm_bf16": timed(vllm_norm),
        },
        "versions": {"torch": torch.__version__, "triton": __import__("triton").__version__},
        **provenance(argv, "scripts/p2_2a_kernel_time.py"),
    }
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["timing"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
