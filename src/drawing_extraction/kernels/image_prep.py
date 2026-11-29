"""Fused image preparation for the Qwen vision encoder (spec P2.2, part A).

One Triton kernel turns a decoded 8-bit image on the GPU into the encoder's
`pixel_values`: resize, rescale + normalize, patch layout (with the temporal
copy) and cast, in one pass over the output.

The reference is the served path (vLLM 0.33.0 with its default
`mm_device_do_normalize`): `Qwen2VLImageProcessor` (transformers 5.20.2)
resizes the uint8 RGB image with torchvision's uint8 antialiased bicubic
(`tvF.resize(..., BICUBIC, antialias=True)`) on the CPU and lays it out in
patches, still uint8 (rescale and normalize are switched off); the GPU then
applies vLLM's `FusedMMInputNorm`, `x * weight + bias` in FP32 with
weight = rescale / std and bias = -mean / std, emitting the encoder's dtype.
The kernel produces either the served uint8 `pixel_values` or, fused, the
normalized tensor the encoder consumes. torchvision's uint8 path is
fixed-point: per pass, int16 weights with a precision chosen from the largest
weight, an int32 sum started at half a unit, an arithmetic shift and a clamp
to 0..255; the horizontal pass runs first and its result is uint8; a pass is
skipped when that size does not change. `resize_weights` mirrors that
arithmetic exactly (checked against `tvF.resize` in the tests), so the
kernel's resize is bit-identical, not merely close.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import torch
import triton
import triton.language as tl

PATCH = 16
MERGE = 2
TEMPORAL = 2
CHANNELS = 3
# Qwen3.5 processor config: image_mean = image_std = 0.5, rescale 1/255 (default)
IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)
RESCALE = 1 / 255


def _cubic(x: float, a: float = -0.5) -> float:
    """The antialias bicubic filter (a = -0.5, as PIL and torchvision AA)."""
    x = abs(x)
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    if x < 2.0:
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a
    return 0.0


@lru_cache(maxsize=32)
def resize_weights(in_size: int, out_size: int) -> tuple[list[int], list[list[int]], int]:
    """Fixed-point taps of one resize pass: (first index, int weights, precision).

    Mirrors torchvision/PyTorch's uint8 antialiased bicubic: support
    2 * scale when downscaling (2 when upscaling), centres at
    scale * (i + 0.5), weights normalized to sum 1, then rounded to int with
    the largest precision that keeps the largest weight below 2**15.
    """
    if in_size < 1 or out_size < 1:
        raise ValueError(f"sizes must be positive, got {in_size} -> {out_size}")
    scale = in_size / out_size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    inv = 1.0 / scale if scale >= 1.0 else 1.0
    firsts: list[int] = []
    rows: list[list[float]] = []
    for i in range(out_size):
        centre = scale * (i + 0.5)
        lo = max(int(centre - support + 0.5), 0)
        size = min(int(centre + support + 0.5), in_size) - lo
        w = [_cubic((j + lo - centre + 0.5) * inv) for j in range(size)]
        total = sum(w)
        if total != 0.0:
            w = [v / total for v in w]
        firsts.append(lo)
        rows.append(w)
    w_max = max(max(r) for r in rows)
    precision = 0
    while precision < 15:
        if int(0.5 + w_max * (1 << (precision + 1))) >= (1 << 15):
            break
        precision += 1
    ints = [[int(v * (1 << precision) + (0.5 if v >= 0 else -0.5)) for v in r] for r in rows]
    return firsts, ints, precision


def target_size(height: int, width: int, factor: int = PATCH * MERGE) -> tuple[int, int]:
    """`smart_resize` of the processor for this model's limits (the pixel
    limits 65,536 and 16,777,216 from its preprocessor config)."""
    min_pixels, max_pixels = 65_536, 16_777_216
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


_TABLES: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, int, int]] = {}


def _table(in_size: int, out_size: int, device: torch.device) -> tuple[Any, Any, int, int]:
    """Device tables for one pass: first index (out,), weights (out, taps)."""
    key = (in_size, out_size, str(device))
    if key not in _TABLES:
        firsts, ints, precision = resize_weights(in_size, out_size)
        taps = triton.next_power_of_2(max(len(r) for r in ints))
        padded = [r + [0] * (taps - len(r)) for r in ints]
        _TABLES[key] = (
            torch.tensor(firsts, dtype=torch.int32, device=device),
            torch.tensor(padded, dtype=torch.int32, device=device),
            taps,
            precision,
        )
    return _TABLES[key]


@triton.jit
def _fixed_round(acc, prec):
    # int32 sum started at half a unit, arithmetic shift, clamp to uint8
    v = (acc + (1 << (prec - 1))) >> prec
    return tl.minimum(tl.maximum(v, 0), 255)


@triton.jit
def _prep_kernel(
    src,
    out,
    y_first,
    y_w,
    x_first,
    x_w,
    h_in,
    w_in,
    src_cs,
    src_rs,
    grid_w,
    y_prec,
    x_prec,
    w_ptr,
    b_ptr,
    C_IN: tl.constexpr,
    P: tl.constexpr,
    MERGE_: tl.constexpr,
    TEMPORAL_: tl.constexpr,
    TY: tl.constexpr,
    TX: tl.constexpr,
    RESIZE_Y: tl.constexpr,
    RESIZE_X: tl.constexpr,
    OUT_MODE: tl.constexpr,  # 0: uint8 as served, 1: normalized FP32, 2: normalized BF16
):
    # one program = one output patch, in the processor's order
    # (block row, block column, row in block, column in block)
    pid = tl.program_id(0)
    sub = pid % (MERGE_ * MERGE_)
    blk = pid // (MERGE_ * MERGE_)
    blocks_w = grid_w // MERGE_
    ph = (blk // blocks_w) * MERGE_ + sub // MERGE_
    pw = (blk % blocks_w) * MERGE_ + sub % MERGE_
    r = tl.arange(0, P)
    oy = ph * P + r  # output rows (P,)
    ox = pw * P + r  # output columns (P,)
    if RESIZE_X:
        xf = tl.load(x_first + ox)
    out_row = out + pid.to(tl.int64) * (3 * TEMPORAL_ * P * P)
    offs = r[:, None] * P + r[None, :]
    for c in tl.static_range(3):
        if C_IN == 3:  # noqa: SIM108 (constexpr branch inside a Triton kernel)
            base = src + c * src_cs
        else:
            base = src
        if RESIZE_Y:
            yf = tl.load(y_first + oy)
            acc = tl.zeros((P, P), dtype=tl.int32)
            for k in tl.static_range(TY):
                wk = tl.load(y_w + oy * TY + k)  # (P,)
                row = tl.minimum(yf + k, h_in - 1)
                if RESIZE_X:
                    hacc = tl.zeros((P, P), dtype=tl.int32)
                    for j in tl.static_range(TX):
                        wj = tl.load(x_w + ox * TX + j)
                        col = tl.minimum(xf + j, w_in - 1)
                        px = tl.load(base + row[:, None] * src_rs + col[None, :]).to(tl.int32)
                        hacc += px * wj[None, :]
                    h = _fixed_round(hacc, x_prec)
                else:
                    h = tl.load(base + row[:, None] * src_rs + ox[None, :]).to(tl.int32)
                acc += h * wk[:, None]
            v = _fixed_round(acc, y_prec)
        else:
            if RESIZE_X:
                hacc = tl.zeros((P, P), dtype=tl.int32)
                for j in tl.static_range(TX):
                    wj = tl.load(x_w + ox * TX + j)
                    col = tl.minimum(xf + j, w_in - 1)
                    px = tl.load(base + oy[:, None] * src_rs + col[None, :]).to(tl.int32)
                    hacc += px * wj[None, :]
                v = _fixed_round(hacc, x_prec)
            else:
                v = tl.load(base + oy[:, None] * src_rs + ox[None, :]).to(tl.int32)
        if OUT_MODE == 0:
            f = v.to(tl.uint8)
        else:
            # vLLM FusedMMInputNorm: x * weight[c] + bias[c] in FP32
            f = v.to(tl.float32) * tl.load(w_ptr + c) + tl.load(b_ptr + c)
            if OUT_MODE == 2:
                f = f.to(tl.bfloat16)
        for t in tl.static_range(TEMPORAL_):
            tl.store(out_row + (c * TEMPORAL_ + t) * P * P + offs, f)


_OUT_MODES = {torch.uint8: 0, torch.float32: 1, torch.bfloat16: 2}


def norm_params(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """weight, bias as vLLM's `FusedMMInputNorm` builds them (FP32 buffers)."""
    mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32)
    std = torch.tensor(IMAGE_STD, dtype=torch.float32)
    return (RESCALE / std).to(device), (-mean / std).to(device)


def normalize_reference(pixels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """vLLM's `x * weight + bias` with one FP32 rounding (as a fused
    multiply-add), computed exactly in FP64 first; for tests."""
    w, b = norm_params()
    x = pixels.reshape(pixels.shape[0], 3, -1).double()
    y = x * w.double().view(1, 3, 1) + b.double().view(1, 3, 1)
    return y.float().view(pixels.shape).to(dtype)


def prepare_pixels(
    image: torch.Tensor,
    dtype: torch.dtype = torch.uint8,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """`pixel_values` (patches, 1536) and `image_grid_thw` for one image.

    `image` is uint8 on the GPU, (H, W) grayscale or (C, H, W) with C in
    {1, 3}; grayscale is the RGB conversion's three equal channels.
    `dtype` uint8 gives the served `pixel_values`; float32 or bfloat16 gives
    them normalized as vLLM's input norm does (weight, bias default to the
    model's processor config).
    """
    if image.dtype != torch.uint8 or not image.is_cuda:
        raise ValueError("image must be a uint8 CUDA tensor")
    if image.dim() == 2:
        image = image.unsqueeze(0)
    c_in, h_in, w_in = image.shape
    if c_in not in (1, 3):
        raise ValueError(f"1 or 3 channels expected, got {c_in}")
    if image.stride(2) != 1:
        image = image.contiguous()
    if dtype not in _OUT_MODES:
        raise ValueError(f"dtype must be uint8, float32 or bfloat16, got {dtype}")
    if weight is None or bias is None:
        weight, bias = _device_norm(image.device)
    h, w = target_size(h_in, w_in)
    gh, gw = h // PATCH, w // PATCH
    out = torch.empty(
        (gh * gw, CHANNELS * TEMPORAL * PATCH * PATCH), dtype=dtype, device=image.device
    )
    resize_y, resize_x = h != h_in, w != w_in
    yf, yw, ty, yp = _table(h_in, h, image.device) if resize_y else (out, out, 1, 1)
    xf, xw, tx, xp = _table(w_in, w, image.device) if resize_x else (out, out, 1, 1)
    _prep_kernel[(gh * gw,)](
        image,
        out,
        yf,
        yw,
        xf,
        xw,
        h_in,
        w_in,
        image.stride(0),
        image.stride(1),
        gw,
        yp,
        xp,
        weight,
        bias,
        C_IN=c_in,
        P=PATCH,
        MERGE_=MERGE,
        TEMPORAL_=TEMPORAL,
        TY=ty,
        TX=tx,
        RESIZE_Y=resize_y,
        RESIZE_X=resize_x,
        OUT_MODE=_OUT_MODES[dtype],
    )
    return out, (1, gh, gw)


_NORM: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _device_norm(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if str(device) not in _NORM:
        _NORM[str(device)] = norm_params(device)
    return _NORM[str(device)]


def reference_pixels(image: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """The processor's arithmetic in plain torch on the CPU (for tests):
    torchvision uint8 resize, then the patch layout with the temporal copy,
    still uint8 (rescale and normalize off, as vLLM serves it)."""
    import torchvision.transforms.v2.functional as tvF
    from torchvision.transforms import InterpolationMode

    if image.dim() == 2:
        image = image.unsqueeze(0)
    if image.shape[0] == 1:
        image = image.expand(3, -1, -1).contiguous()
    h, w = target_size(image.shape[1], image.shape[2])
    x = tvF.resize(image, [h, w], interpolation=InterpolationMode.BICUBIC, antialias=True)
    gh, gw = h // PATCH, w // PATCH
    p = x.reshape(3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    p = p.permute(1, 4, 2, 5, 0, 3, 6)
    p = p.unsqueeze(5).expand(-1, -1, -1, -1, -1, TEMPORAL, -1, -1)
    return p.reshape(gh * gw, CHANNELS * TEMPORAL * PATCH * PATCH), (1, gh, gw)
