"""KV-cache budget for vLLM at a given concurrency (spec P1.3, "VRAM").

vLLM's default reserves 90 % of the card, which would make every memory number
about 21 GB. Instead the cache is sized to what C sequences of `max_model_len`
need: K/V of the full-attention layers per token, plus one Gated DeltaNet
state (recurrent + conv) per sequence for the linear-attention layers. A 5 %
margin plus a fixed 32 MiB cover vLLM's block rounding and page padding (at
C = 1 the 5 % alone fell short: vLLM wanted about 10 % more than the formula).
The launcher then checks that vLLM itself reports room for at least C such
sequences.

Usage: python -m drawing_extraction.engine.kv_budget CONFIG.json MAX_LEN C
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


def per_sequence_bytes(config: dict[str, Any], max_model_len: int) -> int:
    text = config.get("text_config", config)
    layers = text["layer_types"]
    full = sum(t == "full_attention" for t in layers)
    linear = sum(t == "linear_attention" for t in layers)
    kv = full * 2 * text["num_key_value_heads"] * text["head_dim"] * 2 * max_model_len
    heads_v = text["linear_num_value_heads"]
    recurrent = heads_v * text["linear_key_head_dim"] * text["linear_value_head_dim"]
    recurrent *= DTYPE_BYTES[text.get("mamba_ssm_dtype", "bfloat16")]
    conv_dim = 2 * text["linear_num_key_heads"] * text["linear_key_head_dim"]
    conv_dim += heads_v * text["linear_value_head_dim"]
    conv = conv_dim * (text["linear_conv_kernel_dim"] - 1) * 2
    return int(kv + linear * (recurrent + conv))


HEADROOM = 32 * 1024 * 1024


def kv_cache_bytes(
    config: dict[str, Any],
    max_model_len: int,
    concurrency: int,
    margin: float = 1.05,
    headroom: int = HEADROOM,
) -> int:
    if concurrency < 1 or max_model_len < 1:
        raise ValueError("concurrency and max_model_len must be >= 1")
    return math.ceil(per_sequence_bytes(config, max_model_len) * concurrency * margin) + headroom


def main() -> int:
    config = json.loads(Path(sys.argv[1]).read_text())
    print(kv_cache_bytes(config, int(sys.argv[2]), int(sys.argv[3])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
