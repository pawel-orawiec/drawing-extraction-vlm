"""INT8 Q·Kᵀ / FP16 P·V attention for the vision encoder (spec P2.2, part B).

The method is SageAttention's (Zhang et al., "SageAttention: Accurate 8-bit
attention for plug-and-play inference acceleration", 2024); the code is ours:

1. K is smoothed: its mean over the tokens of each image (per head) is
   subtracted. This is exact under softmax, because it shifts every score
   of a query row by the same amount.
2. Q and K are quantized to INT8 with one scale per token and head
   (symmetric, round half away from zero). Q's scale also carries the
   softmax scale and log2(e), so the softmax runs in base 2.
3. Q·Kᵀ is an INT8 tensor-core product with INT32 sums, rescaled to FP32.
4. V is converted to FP16 once per call (heads-major); P·V runs in FP16
   with FP16 sums inside one key block, accumulated in FP32
   across blocks (online softmax, as in FlashAttention).

Inputs are vLLM's views: ``(tokens, heads, head_dim)`` with the images packed
one after another and ``cu_seqlens`` marking where each image starts. The
last dimension must be contiguous; other strides are free, so V is read in
place from the fused QKV projection.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import torch
import triton
import triton.language as tl

LOG2E = 1.0 / math.log(2.0)


@triton.jit
def _quant_kernel(
    x_ptr,
    mean_ptr,
    seq_ptr,
    out_ptr,
    scale_ptr,
    total,
    stride_t,
    stride_h,
    mult,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    SUB_MEAN: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t = pid_t * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    mask = t < total
    x = tl.load(
        x_ptr + t[:, None] * stride_t + h * stride_h + d[None, :], mask=mask[:, None], other=0.0
    )
    x = x.to(tl.float32)
    if SUB_MEAN:
        s = tl.load(seq_ptr + t, mask=mask, other=0)
        x = x - tl.load(
            mean_ptr + (s[:, None] * H + h) * D + d[None, :], mask=mask[:, None], other=0.0
        )
    x = x * mult
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / 127.0
    y = x / scale[:, None]
    y = tl.where(y >= 0, y + 0.5, y - 0.5)  # the cast truncates: round half away from zero
    tl.store(out_ptr + (h * total + t[:, None]) * D + d[None, :], y.to(tl.int8), mask=mask[:, None])
    tl.store(scale_ptr + h * total + t, scale, mask=mask)


def _attn_configs() -> list[Any]:
    return [
        triton.Config({"BM": bm, "BN": bn}, num_warps=w, num_stages=s)
        for bm, bn, w, s in [
            (128, 64, 4, 3),
            (128, 64, 8, 3),
            (128, 128, 8, 3),
            (64, 64, 4, 3),
            (128, 64, 4, 4),
            (128, 32, 4, 4),
        ]
    ]


@triton.autotune(configs=_attn_configs(), key=["H", "D", "MAX_SEQLEN_BUCKET"])
@triton.jit
def _attn_kernel(
    q_ptr,
    qs_ptr,
    k_ptr,
    ks_ptr,
    v_ptr,
    o_ptr,
    cu_ptr,
    total,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    MAX_SEQLEN_BUCKET,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    start = tl.load(cu_ptr + b)
    n = tl.load(cu_ptr + b + 1) - start
    if pid_m * BM >= n:
        return
    rm = pid_m * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rd = tl.arange(0, D)
    row_ok = rm < n
    base = h * total + start
    q = tl.load(q_ptr + (base + rm[:, None]) * D + rd[None, :], mask=row_ok[:, None], other=0)
    qs = tl.load(qs_ptr + base + rm, mask=row_ok, other=0.0)
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)
    for s0 in range(0, n, BN):
        cols = s0 + rn
        col_ok = cols < n
        k = tl.load(k_ptr + (base + cols[:, None]) * D + rd[None, :], mask=col_ok[:, None], other=0)
        ks = tl.load(ks_ptr + base + cols, mask=col_ok, other=0.0)
        # score = qs * x with x = (q8 . k8) * ks; qs > 0, so the row max is qs * max(x)
        # and the exponent is one fused multiply-add per score
        x = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * ks[None, :]
        x = tl.where(col_ok[None, :], x, float("-inf"))
        m_new = tl.maximum(m_i, qs * tl.max(x, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(x * qs[:, None] - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(
            v_ptr + (start + cols[:, None]) * stride_vt + h * stride_vh + rd[None, :],
            mask=col_ok[:, None],
            other=0.0,
        ).to(tl.float16)
        pv = tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
        acc = acc * alpha[:, None] + pv.to(tl.float32)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(
        o_ptr + (start + rm[:, None]) * stride_ot + h * stride_oh + rd[None, :],
        out.to(o_ptr.dtype.element_ty),
        mask=row_ok[:, None],
    )


def _check(x: torch.Tensor, name: str) -> None:
    if x.dim() != 3 or x.stride(-1) != 1:
        raise ValueError(f"{name} must be (tokens, heads, head_dim) with a contiguous last dim")


def seq_ids(cu_seqlens: torch.Tensor, total: int) -> torch.Tensor:
    """Image index of every packed token (no host synchronisation)."""
    tokens = torch.arange(total, device=cu_seqlens.device, dtype=cu_seqlens.dtype)
    return torch.searchsorted(cu_seqlens[1:].contiguous(), tokens, right=True).to(torch.int32)


@triton.jit
def _mean_partial_kernel(
    x_ptr,
    cu_ptr,
    out_ptr,
    stride_t,
    stride_h,
    n_seq,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    SPLIT: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    part = tl.program_id(2)
    start = tl.load(cu_ptr + b)
    end = tl.load(cu_ptr + b + 1)
    d = tl.arange(0, D)
    acc = tl.zeros((BT, D), dtype=tl.float32)
    for t0 in range(start + part * BT, end, BT * SPLIT):
        t = t0 + tl.arange(0, BT)
        acc += tl.load(
            x_ptr + t[:, None] * stride_t + h * stride_h + d[None, :],
            mask=(t < end)[:, None],
            other=0.0,
        ).to(tl.float32)
    tl.store(out_ptr + ((part * n_seq + b) * H + h) * D + d, tl.sum(acc, axis=0))


def k_means(
    k: torch.Tensor, cu_seqlens: torch.Tensor, split: int = 8, block_tokens: int = 64
) -> torch.Tensor:
    """Mean of K over the tokens of each image, per head: (images, heads, head_dim), FP32.

    A fixed-order reduction, so the result is deterministic and an image's mean
    depends only on its own tokens.
    """
    _check(k, "k")
    n_seq = cu_seqlens.numel() - 1
    heads, dim = k.shape[1:]
    partial = torch.empty((split, n_seq, heads, dim), device=k.device, dtype=torch.float32)
    _mean_partial_kernel[(n_seq, heads, split)](
        k,
        cu_seqlens,
        partial,
        k.stride(0),
        k.stride(1),
        n_seq,
        H=heads,
        D=dim,
        BT=block_tokens,
        SPLIT=split,
    )
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).clamp(min=1).to(torch.float32)
    return partial.sum(0) / lengths[:, None, None]


def quantize(
    x: torch.Tensor,
    mult: float,
    mean: torch.Tensor | None = None,
    ids: torch.Tensor | None = None,
    block_tokens: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(tokens, heads, dim) → INT8 (heads, tokens, dim) and FP32 scales (heads, tokens)."""
    _check(x, "x")
    total, heads, dim = x.shape
    out = torch.empty((heads, total, dim), device=x.device, dtype=torch.int8)
    scale = torch.empty((heads, total), device=x.device, dtype=torch.float32)
    sub = mean is not None
    grid = (triton.cdiv(total, block_tokens), heads)
    _quant_kernel[grid](
        x,
        mean if sub else scale,
        ids if sub else scale,
        out,
        scale,
        total,
        x.stride(0),
        x.stride(1),
        mult,
        H=heads,
        D=dim,
        BT=block_tokens,
        SUB_MEAN=sub,
    )
    return out, scale


def prepare_v(v: torch.Tensor) -> torch.Tensor:
    """(tokens, heads, dim) → FP16 (heads, tokens, dim), once per call, not per query block."""
    return v.transpose(0, 1).to(torch.float16, memory_format=torch.contiguous_format)


def int8_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float | None = None,
    smooth_k: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Non-causal attention over packed images; returns (tokens, heads, dim) in q's dtype."""
    for x, name in ((q, "q"), (k, "k"), (v, "v")):
        _check(x, name)
    total, heads, dim = q.shape
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v must have the same shape (no grouped heads)")
    if dim not in (16, 32, 64, 128):
        raise ValueError(f"head_dim {dim} not supported")
    cu = cu_seqlens.to(device=q.device, dtype=torch.int32).contiguous()
    sm_scale = dim**-0.5 if scale is None else scale
    ids = seq_ids(cu, total) if smooth_k else None
    mean = k_means(k, cu) if smooth_k else None
    q8, qs = quantize(q, sm_scale * LOG2E)
    k8, ks = quantize(k, 1.0, mean, ids)
    v16 = prepare_v(v)
    if out is None:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    _check(out, "out")
    n_seq = cu.numel() - 1

    def grid(meta: dict[str, int]) -> tuple[int, int, int]:
        return (triton.cdiv(max_seqlen, meta["BM"]), heads, n_seq)

    _attn_kernel[grid](
        q8,
        qs,
        k8,
        ks,
        v16,
        out,
        cu,
        total,
        v16.stride(1),
        v16.stride(0),
        out.stride(0),
        out.stride(1),
        1 << max(0, max_seqlen - 1).bit_length(),  # autotune once per power of two
        H=heads,
        D=dim,
    )
    return out


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact FP32 attention per image, (tokens, heads, dim) → (tokens, heads, dim) FP32."""
    sm_scale = q.shape[-1] ** -0.5 if scale is None else scale
    out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    bounds = cu_seqlens.tolist()
    for a, b in itertools.pairwise(bounds):
        qf, kf, vf = (x[a:b].float().transpose(0, 1) for x in (q, k, v))  # (heads, n, dim)
        for s in range(0, b - a, 1024):
            scores = torch.matmul(qf[:, s : s + 1024], kf.transpose(1, 2)) * sm_scale
            out[a + s : a + min(s + 1024, b - a)] = torch.matmul(
                torch.softmax(scores, -1), vf
            ).transpose(0, 1)
    return out
