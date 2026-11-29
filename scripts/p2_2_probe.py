"""P2.2b probe (spec docs/specs/p2-2-gpu-kernels.md, part B method step 1; brief p2-2b-probe).

Runs in the vLLM server environment, so torch, Triton and FlashAttention are
the served ones; the timing-only INT8 package comes from a separate folder:

    PYTHONPATH=src:/data/drawing-extraction-vlm/p2.2/pkgs \\
        /data/drawing-extraction-vlm/envs/vllm/bin/python scripts/p2_2_probe.py CMD ...

Commands:
  peak OUT.json                       matmul rates: BF16 / FP16 (FP32 accumulate,
                                      cuBLAS and Triton), FP16 accumulate (Triton),
                                      INT8 (torch._int_mm and Triton)
  capture CKPT BENCH OUT_DIR SHEET..  Q, K, V of every vision-encoder attention
                                      call (PyTorch BF16 model, served processor)
  embed CKPT BENCH OUT.json SHEET..   final vision embeddings, BF16 SDPA vs our INT8
  kernel CAPTURE_DIR OUT.json         our INT8 kernel (P2.2b) vs FlashAttention-2 as
                                      served and sageattn, same inputs as vLLM's
  attn CAPTURE_DIR OUT.json           FlashAttention-2 as served vs sageattn
                                      (INT8 Q.K^T, FP16 P.V): time on the real
                                      shapes, error per layer against an FP32
                                      reference

Timing is rule 1: 20 warmup and 200 timed calls, CUDA events around each
call, p50 / p95 / p99. Outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

WARMUP = 20
TIMED = 200


# ------------------------------------------------------------------ provenance
def _run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return ""


def provenance(argv: list[str]) -> dict[str, Any]:
    import torch

    gpus = [
        g
        for g in _run(
            "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"
        ).splitlines()
        if g
    ]
    versions: dict[str, str] = {"torch": torch.__version__, "cuda": str(torch.version.cuda)}
    for name in ("triton", "vllm", "transformers", "sageattention"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "absent"
    on_3090 = platform.machine() == "x86_64" and any("RTX 3090" in g for g in gpus)
    return {
        "spec": "docs/specs/p2-2-gpu-kernels.md",
        "brief": "p2-2b-probe",
        "git_commit": _run("git", "rev-parse", "HEAD"),
        "git_dirty": bool(_run("git", "status", "--porcelain", "--untracked-files=no")),
        "platform": "rtx3090_server" if on_3090 else "unknown",
        "gpus": gpus,
        "versions": versions,
        "python": sys.executable,
        "command": ["scripts/p2_2_probe.py", *argv],
    }


def quantiles(xs: list[float]) -> dict[str, float]:
    s = sorted(xs)

    def q(p: float) -> float:
        return s[min(len(s) - 1, round(p * (len(s) - 1)))]

    return {
        "n": len(s),
        "p50": q(0.50),
        "p95": q(0.95),
        "p99": q(0.99),
        "mean": statistics.fmean(s),
        "min": s[0],
        "max": s[-1],
    }


def time_cuda(fn: Callable[[], Any], warmup: int = WARMUP, timed: int = TIMED) -> dict[str, float]:
    """Seconds per call, CUDA events around each call (rule 1)."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out: list[float] = []
    for _ in range(timed):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) / 1000)
    return quantiles(out)


def sm_clock_mhz() -> float | None:
    v = _run("nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits")
    try:
        return float(v.splitlines()[0])
    except (ValueError, IndexError):
        return None


def write_new(path: Path, data: dict[str, Any]) -> None:
    if path.exists():
        raise SystemExit(f"error: {path} exists; outputs are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")


# ------------------------------------------------------------------ peak
def _triton_matmul() -> Callable[..., Any]:
    import torch
    import triton
    import triton.language as tl

    configs = [
        triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=s)
        for bm, bn, bk, w, s in [
            (128, 128, 32, 4, 3),
            (128, 256, 32, 8, 3),
            (256, 128, 32, 8, 3),
            (128, 128, 64, 4, 4),
            (128, 256, 64, 8, 3),
            (64, 128, 64, 4, 4),
            (128, 128, 128, 8, 3),
            (128, 256, 128, 8, 3),
            (256, 128, 128, 8, 3),
        ]
    ]

    @triton.autotune(configs=configs, key=["M", "N", "K", "ACC"])
    @triton.jit
    def kernel(
        a, b, c, M, N, K, ACC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
    ):
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        pa = a + rm[:, None] * K + rk[None, :]
        # b is stored N x K (K contiguous), as K is in Q.K^T; INT8 needs this layout to be fast
        pb = b + rk[:, None] + rn[None, :] * K
        if ACC == 0:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
        elif ACC == 1:
            acc = tl.zeros((BM, BN), dtype=tl.float16)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.int32)
        for _ in range(0, K, BK):
            x, y = tl.load(pa), tl.load(pb)
            if ACC == 0:
                acc += tl.dot(x, y, out_dtype=tl.float32)
            elif ACC == 1:
                acc += tl.dot(x, y, out_dtype=tl.float16)
            else:
                acc += tl.dot(x, y, out_dtype=tl.int32)
            pa += BK
            pb += BK
        tl.store(c + rm[:, None] * N + rn[None, :], acc.to(c.dtype.element_ty))

    def run(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, acc: int) -> None:
        """c = a @ b.T for a (M x K) and b (N x K)."""
        m, k = a.shape
        n = b.shape[0]

        def grid(meta: dict[str, int]) -> tuple[int, int]:
            return (m // meta["BM"], n // meta["BN"])

        kernel[grid](a, b, c, m, n, k, acc)

    return run


def peak(out: Path, argv: list[str], size: int = 8192) -> None:
    import torch

    n = size
    flop = 2 * n**3
    dev = "cuda"
    bf = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    hf = bf.to(torch.float16)
    i8 = torch.randint(-127, 128, (n, n), device=dev, dtype=torch.int8)
    tmm = _triton_matmul()
    c16 = torch.empty(n, n, device=dev, dtype=torch.float16)
    cbf = torch.empty(n, n, device=dev, dtype=torch.bfloat16)
    c32 = torch.empty(n, n, device=dev, dtype=torch.int32)
    cases: dict[str, Callable[[], Any]] = {
        "bf16_fp32acc_cublas": lambda: torch.matmul(bf, bf),
        "fp16_fp32acc_cublas": lambda: torch.matmul(hf, hf),
        "bf16_fp32acc_triton": lambda: tmm(bf, bf, cbf, 0),
        "fp16_fp32acc_triton": lambda: tmm(hf, hf, c16, 0),
        "fp16_fp16acc_triton": lambda: tmm(hf, hf, c16, 1),
        "int8_int32acc_torch_int_mm": lambda: torch._int_mm(i8, i8),
        "int8_int32acc_triton": lambda: tmm(i8, i8, c32, 2),
    }
    results: dict[str, Any] = {}
    for name, fn in cases.items():
        t = time_cuda(fn)
        results[name] = {
            "seconds": t,
            "tflops_p50": flop / t["p50"] / 1e12,
            "tflops_best": flop / t["min"] / 1e12,
            "sm_clock_mhz_after": sm_clock_mhz(),
        }
        print(f"{name:30s} {results[name]['tflops_p50']:7.1f} TFLOP/s (p50)", flush=True)
    write_new(
        out,
        {
            **provenance(argv),
            "kind": "matmul-peak",
            "m_n_k": [n, n, n],
            "flop_per_call": flop,
            "results": results,
        },
    )


# ------------------------------------------------------------------ capture
def capture(ckpt: Path, bench: Path, out_dir: Path, sheets: list[str], argv: list[str]) -> None:
    import io

    import torch
    from PIL import Image
    from safetensors.torch import save_file
    from transformers import AttentionInterface, AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    from drawing_extraction.baseline.image import resize_long_side

    if out_dir.exists():
        raise SystemExit(f"error: {out_dir} exists")
    calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def capturing(module: Any, q: Any, k: Any, v: Any, *args: Any, **kw: Any) -> Any:
        # (1, heads, seq, head_dim), after the rotary embedding, as attention sees them
        calls.append((q[0].contiguous().cpu(), k[0].contiguous().cpu(), v[0].contiguous().cpu()))
        return sdpa_attention_forward(module, q, k, v, *args, **kw)

    AttentionInterface.register("p22_capture", capturing)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        ckpt, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()
    visual = model.model.visual
    visual.config._attn_implementation = "p22_capture"
    processor = AutoProcessor.from_pretrained(ckpt)
    meta: dict[str, Any] = {
        **provenance(argv),
        "kind": "attention-capture",
        "checkpoint": str(ckpt),
        "benchmark": str(bench),
        "sheets": {},
    }
    out_dir.mkdir(parents=True)
    for sid in sheets:
        png = resize_long_side((bench / "sheets" / sid / "sheet.png").read_bytes(), 2560)
        image = Image.open(io.BytesIO(png)).convert("RGB")
        feats = processor.image_processor(images=[image], return_tensors="pt")
        pixel_values = feats["pixel_values"].to("cuda", torch.bfloat16)
        grid = feats["image_grid_thw"].to("cuda")
        calls.clear()
        with torch.no_grad():
            visual(pixel_values, grid_thw=grid)
        sheet_dir = out_dir / sid
        sheet_dir.mkdir()
        files: dict[str, str] = {}
        for i, (q, k, v) in enumerate(calls):
            f = sheet_dir / f"layer{i:02d}.safetensors"
            save_file({"q": q, "k": k, "v": v}, str(f))
            files[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        meta["sheets"][sid] = {
            "image_size": list(image.size),
            "grid_thw": grid[0].tolist(),
            "layers": len(calls),
            "qkv_shape": list(calls[0][0].shape) if calls else None,
            "sha256": files,
        }
        print(f"{sid}: {len(calls)} layers, q {meta['sheets'][sid]['qkv_shape']}", flush=True)
    (out_dir / "capture.json").write_text(json.dumps(meta, indent=1) + "\n")


# ------------------------------------------------------------------ attn
def reference_fp32(q: Any, k: Any, v: Any, scale: float, chunk: int = 1024) -> Any:
    """Exact attention in FP32, queries in chunks (heads, seq, dim)."""
    import torch

    qf, kf, vf = q.float(), k.float(), v.float()
    out = torch.empty_like(qf)
    for s in range(0, qf.shape[1], chunk):
        scores = torch.matmul(qf[:, s : s + chunk], kf.transpose(1, 2)) * scale
        out[:, s : s + chunk] = torch.matmul(torch.softmax(scores, dim=-1), vf)
    return out


def errors(x: Any, ref: Any) -> dict[str, float]:
    """Max / mean absolute error and cosine similarity (whole tensor, and the worst token)."""
    import torch

    d = (x.float() - ref).abs()
    xf, rf = x.float().reshape(-1), ref.reshape(-1)
    tok = torch.nn.functional.cosine_similarity(
        x.float().transpose(0, 1).reshape(x.shape[1], -1),
        ref.transpose(0, 1).reshape(ref.shape[1], -1),
        dim=-1,
    )
    return {
        "max_abs": d.max().item(),
        "mean_abs": d.mean().item(),
        "ref_abs_mean": ref.abs().mean().item(),
        "cosine": torch.nn.functional.cosine_similarity(xf, rf, dim=0).item(),
        "cosine_worst_token": tok.min().item(),
    }


def attn(cap: Path, out: Path, argv: list[str]) -> None:
    import torch
    from safetensors.torch import load_file
    from sageattention import sageattn
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func, get_flash_attn_version

    fa_version = get_flash_attn_version(head_size=64)
    meta = json.loads((cap / "capture.json").read_text())
    sheets = list(meta["sheets"])

    def load(sid: str, layer: int) -> tuple[Any, Any, Any]:
        t = load_file(str(cap / sid / f"layer{layer:02d}.safetensors"), device="cuda")
        return t["q"], t["k"], t["v"]  # (heads, seq, dim), bf16

    def fa(q: Any, k: Any, v: Any) -> Any:
        # as vLLM's vit wrapper calls it: (tokens, heads, dim), one sequence
        n = q.shape[1]
        cu = torch.tensor([0, n], dtype=torch.int32, device=q.device)
        qt, kt, vt = (x.transpose(0, 1).contiguous() for x in (q, k, v))
        o = flash_attn_varlen_func(
            qt,
            kt,
            vt,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=n,
            max_seqlen_k=n,
            dropout_p=0.0,
            causal=False,
            softmax_scale=q.shape[-1] ** -0.5,
            fa_version=fa_version,
            out=torch.empty_like(qt),
        )
        return o.transpose(0, 1)

    def sage(q: Any, k: Any, v: Any) -> Any:
        # sageattn smooths K in place: give it its own copy
        return sageattn(
            q[None], k[None].clone(), v[None], tensor_layout="HND", is_causal=False, smooth_k=True
        )[0]

    # timing on the real shape (layer 0 of the first sheet); layout copies excluded
    q, k, v = load(sheets[0], 0)
    n = q.shape[1]
    qt, kt, vt = (x.transpose(0, 1).contiguous() for x in (q, k, v))
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    o_fa = torch.empty_like(qt)
    qb, vb = q[None].contiguous(), v[None].contiguous()
    kb = k[None].contiguous()
    k_work = torch.empty_like(kb)

    def fa_call() -> None:
        flash_attn_varlen_func(
            qt,
            kt,
            vt,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=n,
            max_seqlen_k=n,
            dropout_p=0.0,
            causal=False,
            softmax_scale=64**-0.5,
            fa_version=fa_version,
            out=o_fa,
        )

    def sage_call() -> None:
        k_work.copy_(kb)  # the in-place smoothing needs a fresh K; this copy is timed
        sageattn(qb, k_work, vb, tensor_layout="HND", is_causal=False, smooth_k=True)

    def k_copy() -> None:
        k_work.copy_(kb)

    flop = 4 * n * n * q.shape[0] * q.shape[-1]
    timing: dict[str, Any] = {}
    for name, fn in (
        ("flash_attn_served", fa_call),
        ("sageattn_int8", sage_call),
        ("k_copy_only", k_copy),
    ):
        t = time_cuda(fn)
        timing[name] = {
            "seconds": t,
            "tflops_p50": flop / t["p50"] / 1e12,
            "sm_clock_mhz_after": sm_clock_mhz(),
        }
        print(
            f"{name:20s} p50 {t['p50'] * 1000:7.2f} ms  {flop / t['p50'] / 1e12:6.1f} TFLOP/s",
            flush=True,
        )
    ratio = (
        timing["flash_attn_served"]["seconds"]["p50"] / timing["sageattn_int8"]["seconds"]["p50"]
    )
    ratio_no_copy = timing["flash_attn_served"]["seconds"]["p50"] / (
        timing["sageattn_int8"]["seconds"]["p50"] - timing["k_copy_only"]["seconds"]["p50"]
    )
    print(f"speed ratio FA2 / sageattn (p50): {ratio:.2f} (without the K copy {ratio_no_copy:.2f})")

    # accuracy glimpse: every layer of every captured sheet
    acc: dict[str, list[dict[str, Any]]] = {}
    for sid in sheets:
        rows = []
        for layer in range(meta["sheets"][sid]["layers"]):
            q, k, v = load(sid, layer)
            ref = reference_fp32(q, k, v, q.shape[-1] ** -0.5)
            rows.append(
                {
                    "layer": layer,
                    "flash_attn_bf16": errors(fa(q, k, v), ref),
                    "sageattn_int8": errors(sage(q, k, v), ref),
                }
            )
            del ref
        acc[sid] = rows
        worst = min(r["sageattn_int8"]["cosine_worst_token"] for r in rows)
        print(f"{sid}: sageattn worst-token cosine {worst:.5f}", flush=True)
    write_new(
        out,
        {
            **provenance(argv),
            "kind": "attention-probe",
            "capture": str(cap),
            "fa_version": fa_version,
            "shape_heads_seq_dim": list(q.shape),
            "flop_per_call": flop,
            "timing_sheet_layer": [sheets[0], 0],
            "timing": timing,
            "speed_ratio_p50": ratio,
            "speed_ratio_p50_without_k_copy": ratio_no_copy,
            "accuracy_vs_fp32": acc,
        },
    )


# ------------------------------------------------------------------ kernel
def kernel(cap: Path, out: Path, argv: list[str]) -> None:
    """Our INT8 kernel (P2.2b phase 2) against FlashAttention-2 as served and sageattn."""
    import torch
    from safetensors.torch import load_file
    from sageattention import sageattn
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func, get_flash_attn_version

    from drawing_extraction.kernels import int8_attention as ka

    fa_version = get_flash_attn_version(head_size=64)
    meta = json.loads((cap / "capture.json").read_text())
    sheets = list(meta["sheets"])

    def load(sid: str, layer: int) -> tuple[Any, Any, Any]:
        """As vLLM hands them over: q, k contiguous (tokens, heads, dim), v a view of fused qkv."""
        t = load_file(str(cap / sid / f"layer{layer:02d}.safetensors"), device="cuda")
        fused = torch.stack([t[n].transpose(0, 1) for n in ("q", "k", "v")], dim=1)
        return fused[:, 0].contiguous(), fused[:, 1].contiguous(), fused[:, 2]

    def fa(q: Any, k: Any, v: Any, cu: Any, n: int, o: Any) -> Any:
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=n,
            max_seqlen_k=n,
            dropout_p=0.0,
            causal=False,
            softmax_scale=64**-0.5,
            fa_version=fa_version,
            out=o,
        )

    q, k, v = load(sheets[0], 0)
    n, heads, dim = q.shape
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    o_fa, o_ours = torch.empty_like(q), torch.empty_like(q)
    q8, qs = ka.quantize(q, dim**-0.5 * ka.LOG2E)
    k8, ks = ka.quantize(k, 1.0, ka.k_means(k, cu), ka.seq_ids(cu, n))
    v16 = ka.prepare_v(v)
    qh, kh, vh = (x.transpose(0, 1)[None].contiguous() for x in (q, k, v))
    k_work = torch.empty_like(kh)

    def attn_only() -> None:
        def grid(m: dict[str, int]) -> tuple[int, int, int]:
            return (-(-n // m["BM"]), heads, 1)

        ka._attn_kernel[grid](
            q8,
            qs,
            k8,
            ks,
            v16,
            o_ours,
            cu,
            n,
            v16.stride(1),
            v16.stride(0),
            o_ours.stride(0),
            o_ours.stride(1),
            1 << (n - 1).bit_length(),
            H=heads,
            D=dim,
        )

    def sage() -> None:
        k_work.copy_(kh)
        sageattn(qh, k_work, vh, tensor_layout="HND", is_causal=False, smooth_k=True)

    cases: dict[str, Callable[[], Any]] = {
        "flash_attn_served": lambda: fa(q, k, v, cu, n, o_fa),
        "ours_int8_full": lambda: ka.int8_attention(q, k, v, cu, n, out=o_ours),
        "ours_attention_kernel_only": attn_only,
        "ours_k_mean": lambda: ka.k_means(k, cu),
        "ours_quantize_q": lambda: ka.quantize(q, dim**-0.5 * ka.LOG2E),
        "ours_prepare_v": lambda: ka.prepare_v(v),
        "sageattn_1_0_6": sage,
    }
    flop = 4 * n * n * heads * dim
    timing: dict[str, Any] = {}
    for name, fn in cases.items():
        t = time_cuda(fn)
        timing[name] = {
            "seconds": t,
            "tflops_p50": flop / t["p50"] / 1e12,
            "sm_clock_mhz_after": sm_clock_mhz(),
        }
        print(
            f"{name:28s} p50 {t['p50'] * 1000:7.3f} ms  p99 {t['p99'] * 1000:7.3f} ms", flush=True
        )
    best = {k: v for k, v in ka._attn_kernel.best_config.all_kwargs().items()}
    p50 = {k: v["seconds"]["p50"] for k, v in timing.items()}
    ratio = p50["flash_attn_served"] / p50["ours_int8_full"]
    print(f"FA2 / ours (full call, p50): {ratio:.2f}; best config {best}")

    acc: dict[str, list[dict[str, Any]]] = {}
    for sid in sheets:
        rows = []
        for layer in range(meta["sheets"][sid]["layers"]):
            q, k, v = load(sid, layer)
            ref = reference_fp32(*(x.transpose(0, 1) for x in (q, k, v)), dim**-0.5)
            mine = ka.int8_attention(q, k, v, cu, n).transpose(0, 1)
            theirs = fa(q, k, v, cu, n, torch.empty_like(q)).transpose(0, 1)
            rows.append(
                {
                    "layer": layer,
                    "flash_attn_bf16": errors(theirs, ref),
                    "ours_int8": errors(mine, ref),
                }
            )
            del ref
        acc[sid] = rows
        print(
            f"{sid}: ours worst-token cosine "
            f"{min(r['ours_int8']['cosine_worst_token'] for r in rows):.5f}",
            flush=True,
        )
    write_new(
        out,
        {
            **provenance(argv),
            "kind": "kernel-bench",
            "capture": str(cap),
            "fa_version": fa_version,
            "shape_tokens_heads_dim": [n, heads, dim],
            "flop_per_call": flop,
            "timing_sheet_layer": [sheets[0], 0],
            "timing": timing,
            "best_config": best,
            "speed_ratio_fa_over_ours_p50": ratio,
            "accuracy_vs_fp32": acc,
            "kernel": "src/drawing_extraction/kernels/int8_attention.py",
        },
    )


# ------------------------------------------------------------------ embed
def embed(ckpt: Path, bench: Path, out: Path, sheets: list[str], argv: list[str]) -> None:
    """Final vision embeddings with BF16 SDPA attention vs our INT8 kernel (same weights)."""
    import io

    import torch
    from PIL import Image
    from transformers import AttentionInterface, AutoProcessor, Qwen3_5ForConditionalGeneration

    from drawing_extraction.baseline.image import resize_long_side
    from drawing_extraction.kernels.int8_attention import int8_attention

    def ours(module: Any, q: Any, k: Any, v: Any, *args: Any, **kw: Any) -> Any:
        # (1, heads, seq, dim) -> (seq, heads, dim) views; output (1, seq, heads, dim) like SDPA's
        qt, kt, vt = (x[0].transpose(0, 1) for x in (q, k, v))
        n = qt.shape[0]
        cu = torch.tensor([0, n], dtype=torch.int32, device=q.device)
        o = int8_attention(qt.contiguous(), kt.contiguous(), vt, cu, n, kw.get("scaling"))
        return o[None], None

    AttentionInterface.register("p22_int8", ours)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        ckpt, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()
    visual = model.model.visual
    processor = AutoProcessor.from_pretrained(ckpt)
    rows: dict[str, Any] = {}
    for sid in sheets:
        png = resize_long_side((bench / "sheets" / sid / "sheet.png").read_bytes(), 2560)
        image = Image.open(io.BytesIO(png)).convert("RGB")
        feats = processor.image_processor(images=[image], return_tensors="pt")
        pv = feats["pixel_values"].to("cuda", torch.bfloat16)
        grid = feats["image_grid_thw"].to("cuda")
        outs = {}
        for impl in ("sdpa", "p22_int8"):
            visual.config._attn_implementation = impl
            with torch.no_grad():
                outs[impl] = visual(pv, grid_thw=grid).pooler_output.float()
        visual.config._attn_implementation = "sdpa"
        visual.float()  # exact reference: the same weights and attention in FP32
        with torch.no_grad():
            ref = visual(pv.float(), grid_thw=grid).pooler_output.float()
        visual.to(torch.bfloat16)
        norms = ref.norm(dim=-1)

        def diff(x: Any, ref: Any = ref, norms: Any = norms) -> dict[str, float]:
            tok = torch.nn.functional.cosine_similarity(x, ref, dim=-1)
            w = int(tok.argmin())
            return {
                "max_abs": (x - ref).abs().max().item(),
                "mean_abs": (x - ref).abs().mean().item(),
                "cosine_mean": tok.mean().item(),
                "cosine_p01": tok.quantile(0.01).item(),
                "cosine_worst_token": tok[w].item(),
                "worst_token_norm_over_median": (norms[w] / norms.median()).item(),
                "tokens_below_0_99": int((tok < 0.99).sum()),
            }

        rows[sid] = {
            "tokens": ref.shape[0],
            "dim": ref.shape[-1],
            "ref_abs_mean": ref.abs().mean().item(),
            "bf16_sdpa_vs_fp32": diff(outs["sdpa"]),
            "int8_vs_fp32": diff(outs["p22_int8"]),
        }
        print(sid, rows[sid], flush=True)
    write_new(
        out,
        {
            **provenance(argv),
            "kind": "vision-embeddings",
            "checkpoint": str(ckpt),
            "reference": "PyTorch BF16, SDPA attention",
            "candidate": "our INT8 kernel",
            "sheets": rows,
        },
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("peak")
    sp.add_argument("out", type=Path)
    sc = sub.add_parser("capture")
    sc.add_argument("ckpt", type=Path)
    sc.add_argument("bench", type=Path)
    sc.add_argument("out_dir", type=Path)
    sc.add_argument("sheets", nargs="+")
    sa = sub.add_parser("attn")
    sa.add_argument("capture", type=Path)
    sa.add_argument("out", type=Path)
    se = sub.add_parser("embed")
    se.add_argument("ckpt", type=Path)
    se.add_argument("bench", type=Path)
    se.add_argument("out", type=Path)
    se.add_argument("sheets", nargs="+")
    sk = sub.add_parser("kernel")
    sk.add_argument("capture", type=Path)
    sk.add_argument("out", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "peak":
        peak(args.out, argv)
    elif args.cmd == "capture":
        capture(args.ckpt, args.bench, args.out_dir, args.sheets, argv)
    elif args.cmd == "embed":
        embed(args.ckpt, args.bench, args.out, args.sheets, argv)
    elif args.cmd == "kernel":
        kernel(args.capture, args.out, argv)
    else:
        attn(args.capture, args.out, argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
