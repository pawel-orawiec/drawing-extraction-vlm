# P2.2a on `dev`: fused image preparation

Platform `rtx3090_server`; spec `docs/specs/p2-2-gpu-kernels.md` (part A).

| Gate point | Target | Result | Met |
|---|---|---|---|
| 1. Parity, 200 sheets | max abs ≤ 1e-3, grid equal | max abs {'uint8': 0.0, 'bfloat16': 0.0, 'float32': 0.0} (uint8 / BF16 / FP32), 0 differing elements, grid 200/200, tokens 200/200 | yes |
| 2. B = 8, S1 + S2 + S3 p50 | ≤ 207.3 ms | 80.8 ms (7.7× vs P2.1's 621.9 ms) | yes |
| 3. DRAM traffic (ncu), 8 sheets | lower than the reference | 500.5 MB vs 875.2 MB (1.75× lower; kernel reads 38.6 vs 225.7 MB, H2D 37.1 vs 224.1 MB) | yes |

| Run | B | Output | S1-S3 p50 / p95 / p99 ms | decode | tiling | ipc | h2d | Same-session reference p50 | Speed-up |
|---|---|---|---|---|---|---|---|---|---|
| gpu-b8 | 8 | bfloat16 | 80.8 / 85.5 / 92.0 | 64.8 | 11.8 | 0.2 | 3.9 | 613.1 (vllm-b8) | 7.59× |
| gpu-b8-uint8 | 8 | uint8 | 80.7 / 86.2 / 89.7 | 64.5 | 11.9 | 0.2 | 4.0 | 613.1 (vllm-b8) | 7.6× |
| gpu-b32 | 32 | bfloat16 | 235.8 / 248.1 / 252.0 | 179.3 | 41.7 | 0.5 | 14.1 | 2478.1 (vllm-b32) | 10.51× |
| gpu-b32-uint8 | 32 | uint8 | 236.5 / 245.6 / 261.3 | 180.1 | 41.1 | 0.5 | 14.0 | 2478.1 (vllm-b32) | 10.48× |

Kernel alone per sheet (CUDA events, p50): BF16 0.113 ms, uint8 0.083 ms; vLLM's input norm on the served uint8 tensor 0.124 ms.
