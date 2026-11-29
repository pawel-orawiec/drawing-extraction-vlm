"""vLLM plugin: our INT8 attention in the vision encoder, vLLM unpatched (spec P2.2, part B).

vLLM builds the encoder's attention from ``MMEncoderAttention``, a CustomOp
that can be replaced out of tree by class name. ``register`` (called by vLLM's
``vllm.general_plugins`` entry point in every process) registers a subclass
whose ``forward_cuda`` is chosen by ``DX_VIT_ATTN``:

- ``fa`` (default): the inherited FlashAttention path, unchanged. Used to show
  the plugin alone leaves the answers unchanged.
- ``int8``: ``int8_attention`` from this package.

Only the FlashAttention backend is replaced; any other backend falls through.
"""

from __future__ import annotations

import os
from typing import Any

MODES = ("fa", "int8")


def mode() -> str:
    value = os.environ.get("DX_VIT_ATTN", "fa")
    if value not in MODES:
        raise ValueError(f"DX_VIT_ATTN={value!r}; expected one of {MODES}")
    return value


def register() -> None:
    from vllm.logger import init_logger
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention

    if "MMEncoderAttention" in op_registry_oot:  # vLLM may load plugins more than once
        return
    selected = mode()
    logger = init_logger("vllm.dx_int8_vitattn")  # under "vllm" so its handlers print it

    @MMEncoderAttention.register_oot(name="MMEncoderAttention")
    class DxMMEncoderAttention(MMEncoderAttention):  # type: ignore[misc]
        _announced = False

        def forward_cuda(
            self,
            query: Any,
            key: Any,
            value: Any,
            cu_seqlens: Any = None,
            max_seqlen: Any = None,
            sequence_lengths: Any = None,
        ) -> Any:
            use_int8 = selected == "int8" and self.is_flash_attn_backend
            if not DxMMEncoderAttention._announced:
                DxMMEncoderAttention._announced = True
                logger.info(
                    "DX vision attention: mode=%s backend=%s path=%s",
                    selected,
                    self.attn_backend,
                    "int8" if use_int8 else "inherited",
                )
            if not use_int8:
                return super().forward_cuda(
                    query, key, value, cu_seqlens, max_seqlen, sequence_lengths
                )
            return self._forward_int8(query, key, value, cu_seqlens, max_seqlen)

        def _forward_int8(
            self, query: Any, key: Any, value: Any, cu_seqlens: Any, max_seqlen: Any
        ) -> Any:
            import torch

            from drawing_extraction.kernels.int8_attention import int8_attention

            if self.num_kv_heads != self.num_heads:
                raise ValueError("grouped heads are not supported by the INT8 path")
            bsz, q_len = query.shape[:2]
            reshaped = query.dim() != 4
            query, key, value = self.view_qkv_to_4d(query, key, value, bsz, q_len, key.size(1))
            if cu_seqlens is None:
                cu_seqlens = torch.arange(
                    0, (bsz + 1) * q_len, q_len, device=query.device, dtype=torch.int32
                )
                max_seqlen = q_len
            fq, fk, fv = (
                x[0] if bsz == 1 else x.reshape(bsz * q_len, *x.shape[2:])
                for x in (query, key, value)
            )
            out = torch.empty(
                (bsz, q_len, self.num_heads, self.head_size), device=query.device, dtype=query.dtype
            )
            flat_out = out.view(bsz * q_len, self.num_heads, self.head_size)
            int8_attention(fq, fk, fv, cu_seqlens, int(max_seqlen), self.scale, out=flat_out)
            return out.reshape(bsz, q_len, -1) if reshaped else out

    logger.info("DX vision attention plugin registered (mode=%s)", selected)
