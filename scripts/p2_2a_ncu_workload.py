"""P2.2a gate point 3 workload: the GPU side of one batch of 8 `dev` sheets.

  reference  the served path's GPU side: the uint8 `pixel_values` (saved by
             scripts/p2_2a_parity.py) copied to the GPU, then vLLM's input norm
             (`fused_mm_input_norm_triton`) to BF16, as the encoder receives it;
  ours       the 8-bit decoded image copied to the GPU, then the fused kernel
             (`prepare_pixels`, BF16).

Each kernel runs once per sheet (Triton compiles on the first call without
extra launches), so `ncu --kernel-name` sees exactly 8 launches. The bytes
copied host-to-device are not kernels; they are written to BYTES_JSON from
the tensor sizes.

  PYTHONPATH=src VLLM_PYTHON scripts/p2_2a_ncu_workload.py MODE REF_DIR BYTES_JSON
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.engine.prep_backends import decode_gray
from drawing_extraction.evaluate import load_benchmark
from drawing_extraction.kernels.image_prep import norm_params, prepare_pixels

BENCH = Path("build/benchmarks/p1.0-dev")
BATCH = 8


def main(argv: list[str]) -> int:
    mode, ref_dir, out = argv[0], Path(argv[1]), Path(argv[2])
    sheets = [s.sheet_id for s in load_benchmark(BENCH, split="dev").sheets][:BATCH]
    h2d = 0
    results = []
    if mode == "reference":
        from vllm.model_executor.layers.fusion.mm_input_norm import fused_mm_input_norm_triton

        weight, bias = norm_params("cuda")
        hosts = [
            torch.from_numpy(np.load(ref_dir / f"{sid}.npz")["pixel_values"]).pin_memory()
            for sid in sheets
        ]
        for host in hosts:
            x = host.to("cuda", non_blocking=True)
            h2d += x.numel() * x.element_size()
            y = torch.empty(x.shape, dtype=torch.bfloat16, device="cuda")
            fused_mm_input_norm_triton(
                x.view(x.shape[0], 3, -1), y.view(y.shape[0], 3, -1), weight, bias
            )
            results.append(y)
    elif mode == "ours":
        arrays = [
            decode_gray(
                base64.b64encode(
                    resize_long_side((BENCH / "sheets" / sid / "sheet.png").read_bytes(), 2560)
                ).decode()
            )
            for sid in sheets
        ]
        for a in arrays:
            x = torch.from_numpy(a).to("cuda")
            h2d += x.numel() * x.element_size()
            y, _ = prepare_pixels(x, torch.bfloat16)
            results.append(y)
    else:
        raise SystemExit(f"mode must be reference or ours, got {mode!r}")
    torch.cuda.synchronize()
    out_bytes = sum(y.numel() * y.element_size() for y in results)
    out.write_text(
        json.dumps(
            {"mode": mode, "sheets": sheets, "h2d_bytes": h2d, "output_bytes": out_bytes}, indent=1
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
