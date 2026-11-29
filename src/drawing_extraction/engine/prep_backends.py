"""Real backends for the offline stage benchmark (spec P2.1, Method 3).

`VllmPrep` runs the path of the vLLM 0.33.0 API server for one request per
sheet: the client's request body (S0), `ImageMediaIO.load_base64` (S1), the
renderer's `_process_multimodal` with the served cache settings (S2: chat
template tokens, image processor, prompt expansion; inside vLLM's own
`set_default_torch_num_threads`), msgpack encode/decode of the multimodal item
as the engine-core hand-off does (S3a), and `group_and_batch_mm_kwargs` to the
GPU with vLLM's pin-memory setting, synchronized (S3b). Run it with the vLLM
environment's Python (`scripts/p2_1_prep_bench.sh`). Not covered: the HTTP
transport, the server's JSON parse and the ZMQ socket copy; the trace covers
those.

`TorchPrep` runs E0's path (`TransformersBackend.generate` for one sheet,
`generate_batch` for more): PIL decode (S1), the processor's
`apply_chat_template` (S2), `.to("cuda")`, synchronized (S3b).

`GpuPrep` is the P2.2a path (spec P2.2 part A): PNG decode on CPU threads,
the 8-bit image through the same hand-off and to the GPU, then one fused
Triton kernel (resize, patch layout, optionally vLLM's normalization).

All import their libraries lazily, so this module imports without them.
"""

from __future__ import annotations

import base64
import io
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from drawing_extraction.engine.prep_bench import BatchTimes
from drawing_extraction.engine.serve_bench import chat_body


def _versions(*names: str) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _messages(prompt: str, image: Any = None) -> list[dict[str, Any]]:
    part: dict[str, Any] = {"type": "image"} if image is None else {"type": "image", "image": image}
    return [{"role": "user", "content": [part, {"type": "text", "text": prompt}]}]


@dataclass
class VllmPrep:
    checkpoint: Path
    max_model_len: int = 9728  # as scripts/p1_3_serve.sh
    _renderer: Any = field(default=None, init=False, repr=False)

    def _load(self) -> None:
        if self._renderer is not None:
            return
        from vllm.config import CacheConfig, ModelConfig, VllmConfig
        from vllm.renderers.registry import renderer_from_config

        model_config = ModelConfig(
            model=str(self.checkpoint),
            dtype="bfloat16",
            max_model_len=self.max_model_len,
            limit_mm_per_prompt={"image": 1},
        )
        config = VllmConfig(
            model_config=model_config, cache_config=CacheConfig(enable_prefix_caching=False)
        )
        self._renderer = renderer_from_config(config)

    def describe(self) -> dict[str, Any]:
        self._load()
        from vllm.v1.worker import gpu_model_runner

        mm = self._renderer.model_config.multimodal_config
        return {
            "engine": "vllm-renderer",
            "checkpoint": str(self.checkpoint),
            "renderer": type(self._renderer).__name__,
            "mm_processor_cache_gb": mm.mm_processor_cache_gb if mm else None,
            "pin_memory": bool(gpu_model_runner.PIN_MEMORY),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "versions": _versions("vllm", "torch", "transformers", "pillow"),
        }

    def _prompt_ids(self, prompt: str) -> list[int]:
        tokenizer = self._renderer.tokenizer
        ids = tokenizer.apply_chat_template(
            _messages(prompt), add_generation_prompt=True, enable_thinking=False, tokenize=True
        )
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return list(ids)

    def prepare(self, pngs: Sequence[bytes], prompt: str) -> BatchTimes:
        import torch
        from vllm.multimodal.inputs import MultiModalKwargsItem
        from vllm.multimodal.media.image import ImageMediaIO
        from vllm.multimodal.utils import group_and_batch_mm_kwargs
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
        from vllm.v1.worker import gpu_model_runner

        self._load()
        stages = dict.fromkeys(("client", "decode", "tiling", "ipc", "h2d"), 0.0)
        tokens: list[int] = []
        hits = 0
        media = ImageMediaIO(image_mode="RGB")
        encoder, decoder = MsgpackEncoder(), MsgpackDecoder(MultiModalKwargsItem)
        for png in pngs:
            t0 = time.perf_counter()
            chat_body(png, prompt)
            data = base64.b64encode(png).decode()  # what the server receives in the data URL
            t1 = time.perf_counter()
            image = media.load_base64("image/png", data).media
            t2 = time.perf_counter()
            # the server renders and tokenizes the chat per request, so S2 includes it
            ids = self._prompt_ids(prompt)
            out = self._renderer._process_multimodal(ids, {"image": image}, None, None)
            t3 = time.perf_counter()
            tokens.append(len(out["prompt_token_ids"]))
            item = out["mm_kwargs"]["image"][0]
            stages["client"] += t1 - t0
            stages["decode"] += t2 - t1
            stages["tiling"] += t3 - t2
            if item is None:  # the sender cache already holds it: nothing is sent or copied
                hits += 1
                continue
            back = decoder.decode(encoder.encode(item))
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            for _ in group_and_batch_mm_kwargs(
                [("image", back)], device="cuda", pin_memory=gpu_model_runner.PIN_MEMORY
            ):
                pass
            torch.cuda.synchronize()
            t5 = time.perf_counter()
            stages["ipc"] += t4 - t3
            stages["h2d"] += t5 - t4
        return BatchTimes(stages, tokens, hits)


@dataclass
class TorchPrep:
    checkpoint: Path
    _processor: Any = field(default=None, init=False, repr=False)

    def _load(self) -> None:
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(str(self.checkpoint))  # type: ignore[no-untyped-call,unused-ignore]

    def describe(self) -> dict[str, Any]:
        import torch

        self._load()
        return {
            "engine": "torch-processor",
            "checkpoint": str(self.checkpoint),
            "processor": type(self._processor).__name__,
            "image_processor": type(self._processor.image_processor).__name__,
            "torch_threads": torch.get_num_threads(),
            "versions": _versions("torch", "transformers", "pillow"),
        }

    def prepare(self, pngs: Sequence[bytes], prompt: str) -> BatchTimes:
        import torch
        from PIL import Image

        self._load()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        images = [Image.open(io.BytesIO(png)).convert("RGB") for png in pngs]
        t1 = time.perf_counter()
        if len(images) == 1:  # E0 at C = 1: TransformersBackend.generate
            conversations: Any = _messages(prompt, images[0])
            extra: dict[str, Any] = {}
        else:  # E0 batched: generate_batch, left padding
            self._processor.tokenizer.padding_side = "left"
            conversations = [_messages(prompt, im) for im in images]
            extra = {"padding": True}
        inputs = self._processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            **extra,
        )
        t2 = time.perf_counter()
        inputs = inputs.to("cuda")
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        tokens = [int(n) for n in inputs["attention_mask"].sum(dim=1).tolist()]
        stages = {"client": 0.0, "decode": t1 - t0, "tiling": t2 - t1, "ipc": 0.0, "h2d": t3 - t2}
        return BatchTimes(stages, tokens, 0)


def decode_gray(data: str) -> Any:
    """S1 of the GPU path: base64 + PNG decode to uint8, without the RGB copy.

    A grayscale sheet stays (H, W); its RGB conversion would be three equal
    channels, which the kernel writes itself. Any other mode is converted to
    RGB and returned (H, W, 3), as the server's `ImageMediaIO` would.
    """
    import numpy as np
    from PIL import Image

    image: Image.Image = Image.open(io.BytesIO(base64.b64decode(data)))
    image.load()
    if image.mode != "L":
        image = image.convert("RGB")
    return np.asarray(image)


@dataclass
class GpuPrep:
    """The P2.2a path (spec P2.2 part A): PNG decode on CPU threads (S1), the
    8-bit pixels through the same msgpack hand-off (S3a) and to the GPU
    (S3b), then the fused Triton kernel and the prompt expansion (S2), all
    synchronized. Runs in the vLLM environment for the served tokenizer.

    `dtype` uint8 gives the served `pixel_values`; bfloat16 or float32 also
    applies vLLM's input normalization inside the kernel (the tensor the
    encoder consumes).
    """

    checkpoint: Path
    threads: int = 16
    dtype: str = "bfloat16"
    _tokens: VllmPrep | None = field(default=None, init=False, repr=False)
    _pool: Any = field(default=None, init=False, repr=False)
    _pad: int = field(default=-1, init=False, repr=False)

    def _load(self) -> None:
        if self._tokens is not None:
            return
        from concurrent.futures import ThreadPoolExecutor

        if self.dtype not in ("uint8", "bfloat16", "float32"):
            raise ValueError(f"dtype must be uint8, bfloat16 or float32, got {self.dtype}")
        if not 1 <= self.threads <= (os.cpu_count() or 1):
            raise ValueError(f"threads must be 1..{os.cpu_count()}, got {self.threads}")
        self._tokens = VllmPrep(self.checkpoint)
        self._tokens._load()
        self._pad = int(self._tokens._renderer.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
        self._pool = ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="dx-decode")

    def describe(self) -> dict[str, Any]:
        self._load()
        return {
            "engine": "gpu-fused",
            "checkpoint": str(self.checkpoint),
            "kernel": "drawing_extraction.kernels.image_prep.prepare_pixels",
            "output_dtype": self.dtype,
            "decode_threads": self.threads,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "versions": _versions("vllm", "torch", "transformers", "pillow", "triton"),
        }

    def prompt_ids(self, prompt: str, grid: tuple[int, int, int]) -> list[int]:
        """The served chat-template tokens with the image placeholder expanded
        to one token per merged 2 x 2 patch block (checked against vLLM's
        expansion by the parity script)."""
        assert self._tokens is not None
        ids = self._tokens._prompt_ids(prompt)
        i = ids.index(self._pad)
        n = grid[0] * grid[1] * grid[2] // 4
        return ids[:i] + [self._pad] * n + ids[i + 1 :]

    def prepare_one(
        self, png: bytes, prompt: str, dtype: str | None = None
    ) -> tuple[Any, tuple[int, int, int], list[int]]:
        """One sheet through the GPU path, untimed (parity); `dtype` overrides."""
        import torch

        from drawing_extraction.kernels.image_prep import prepare_pixels

        self._load()
        pixels = torch.from_numpy(decode_gray(base64.b64encode(png).decode())).cuda()
        if pixels.dim() == 3:
            pixels = pixels.permute(2, 0, 1)
        out, grid = prepare_pixels(pixels, getattr(torch, dtype or self.dtype))
        return out, grid, self.prompt_ids(prompt, grid)

    def prepare(self, pngs: Sequence[bytes], prompt: str) -> BatchTimes:
        import torch
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

        from drawing_extraction.kernels.image_prep import prepare_pixels

        self._load()
        dtype = getattr(torch, self.dtype)
        encoder, decoder = MsgpackEncoder(), MsgpackDecoder(torch.Tensor)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        datas = []
        for png in pngs:
            chat_body(png, prompt)
            datas.append(base64.b64encode(png).decode())
        t1 = time.perf_counter()
        arrays = list(self._pool.map(decode_gray, datas))
        t2 = time.perf_counter()
        moved = [decoder.decode(encoder.encode(torch.from_numpy(a))) for a in arrays]
        t3 = time.perf_counter()
        on_gpu = [t.to("cuda") for t in moved]
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        tokens = []
        for t in on_gpu:
            _, grid = prepare_pixels(t if t.dim() == 2 else t.permute(2, 0, 1), dtype)
            tokens.append(len(self.prompt_ids(prompt, grid)))
        torch.cuda.synchronize()
        t5 = time.perf_counter()
        stages = {
            "client": t1 - t0,
            "decode": t2 - t1,
            "tiling": t5 - t4,
            "ipc": t3 - t2,
            "h2d": t4 - t3,
        }
        return BatchTimes(stages, tokens, 0)
