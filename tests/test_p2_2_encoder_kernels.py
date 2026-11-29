"""Spec P2.2: encoder kernel attribution on a synthetic trace."""

from __future__ import annotations

from drawing_extraction.engine.encoder_kernels import breakdown, calls, compare, group_of
from drawing_extraction.engine.nsys_audit import Kernel, Range, Trace

MS = 1_000_000


def _trace() -> Trace:
    enc = "EncoderRunner.execute_mm_encoder"
    t = Trace()
    t.ranges = [
        Range(enc, 0, 10 * MS, 7),
        Range(enc, 100 * MS, 110 * MS, 7),
        Range("other", 0, 200 * MS, 7),
    ]
    t.kernels = [
        Kernel(1 * MS, 5 * MS, "flash_fwd_kernel", 7, 1 * MS),
        Kernel(5 * MS, 7 * MS, "ampere_bf16_s16816gemm", 7, 2 * MS),
        Kernel(7 * MS, 8 * MS, "vectorized_elementwise_kernel", 7, 3 * MS),
        Kernel(9 * MS, 10 * MS, "flash_fwd_kernel", 9, 4 * MS),  # another thread: not this call
        Kernel(101 * MS, 103 * MS, "_attn_kernel", 7, 101 * MS),
        Kernel(103 * MS, 104 * MS, "_quant_kernel", 7, 102 * MS),
        Kernel(150 * MS, 151 * MS, "flash_fwd_kernel", 7, 150 * MS),  # outside any call
    ]
    return t


def test_groups_by_kernel_name() -> None:
    assert group_of("flash_fwd_kernel") == "attention"
    assert group_of("_attn_kernel") == "attention"
    assert group_of("_mean_partial_kernel") == "int8_preparation"
    assert group_of("sm80_xmma_gemm_bf16") == "gemm"
    assert group_of("rotary_kernel") == "other"


def test_kernels_belong_to_the_call_that_launched_them() -> None:
    found = calls(_trace())
    assert [len(ks) for _, ks in found] == [3, 2]


def test_breakdown_and_compare() -> None:
    b = breakdown(_trace())
    assert b["encoder_calls"] == 2
    assert b["ms_per_call_mean"]["attention"] == 3.0  # (4 + 2) / 2
    assert b["ms_per_call_mean"]["total"] == 5.0  # (7 + 3) / 2
    first = breakdown(_trace(), skip=1)
    assert first["ms_per_call_mean"] == {"attention": 2.0, "int8_preparation": 1.0, "total": 3.0}
    assert compare(b, first, ["attention", "total"]) == {"attention": 1.5, "total": 5.0 / 3.0}
