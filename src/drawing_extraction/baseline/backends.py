"""Model backends. Each turns (image PNG, prompt) into model text.

`OllamaBackend` runs a local quantized model through the ollama HTTP API
(teacher). A PyTorch BF16 backend for the students follows in its own slice.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class BackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int | None
    output_tokens: int | None
    truncated: bool
    seconds: float  # wall clock, informational only (not a latency benchmark)
    extra: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    def describe(self) -> dict[str, Any]:
        """Identity of the model and engine, recorded in run.json."""
        ...

    def generate(self, png: bytes, prompt: str) -> Generation: ...


@dataclass
class OllamaBackend:
    model: str
    host: str = "http://127.0.0.1:11434"
    max_new_tokens: int = 4096
    num_ctx: int = 16384
    seed: int = 0
    think: bool = False
    timeout: float = 900.0

    def _call(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.host + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result: dict[str, Any] = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:300]
            raise BackendError(f"ollama {path}: HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendError(f"ollama {path}: {exc}") from exc
        return result

    def options(self) -> dict[str, Any]:
        return {
            "temperature": 0,
            "top_k": 1,
            "seed": self.seed,
            "num_predict": self.max_new_tokens,
            "num_ctx": self.num_ctx,
        }

    def describe(self) -> dict[str, Any]:
        show = self._call("/api/show", {"model": self.model})
        tags = self._call("/api/tags")
        digest = next(
            (m.get("digest") for m in tags.get("models", []) if m.get("name") == self.model), None
        )
        license_text = str(show.get("license", ""))
        return {
            "engine": "ollama",
            "engine_version": self._call("/api/version").get("version"),
            "model": self.model,
            "model_digest": digest,
            "details": show.get("details", {}),
            "capabilities": show.get("capabilities", []),
            "license_first_line": license_text.strip().splitlines()[0] if license_text else None,
            "options": self.options(),
            "think": self.think,
            "precision": "quantized (see details.quantization_level), not BF16",
        }

    def generate(self, png: bytes, prompt: str) -> Generation:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt, "images": [base64.b64encode(png).decode()]}
            ],
            "stream": False,
            "think": self.think,
            "options": self.options(),
            "keep_alive": "30m",
        }
        start = time.perf_counter()
        result = self._call("/api/chat", payload)
        seconds = time.perf_counter() - start
        message = result.get("message", {})
        return Generation(
            text=str(message.get("content", "")),
            prompt_tokens=result.get("prompt_eval_count"),
            output_tokens=result.get("eval_count"),
            truncated=result.get("done_reason") == "length",
            seconds=seconds,
            extra={"thinking_chars": len(message.get("thinking") or "")},
        )


@dataclass
class TransformersBackend:
    """Raw student in plain PyTorch BF16 (Hugging Face transformers), batch size 1.

    Needs the `gpu` extra. The model's own processor sees the image already
    resized by the harness; its pixel limit is checked to be above the
    sweep's largest image so it never silently downsizes further.
    """

    model_id: str
    revision: str | None = None
    max_new_tokens: int = 4096
    attn_implementation: str = "sdpa"
    adapter: Path | None = None  # PEFT LoRA directory (P1.2), loaded unmerged by default
    merge_adapter: bool = False  # fold the LoRA into the base weights after the load check
    _model: Any = field(default=None, init=False, repr=False)
    _processor: Any = field(default=None, init=False, repr=False)

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor

        if not torch.cuda.is_available():
            raise BackendError("CUDA is not available")
        # transformers is partly untyped; the ignores are unused when it is not installed.
        self._processor = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call,unused-ignore]
            self.model_id, revision=self.revision
        )
        model = load_student_model(
            self.model_id,
            revision=self.revision,
            attn_implementation=self.attn_implementation,
            adapter=self.adapter,
            merge_adapter=self.merge_adapter,
        )
        self._model = model.to("cuda").eval()

    def describe(self) -> dict[str, Any]:
        import torch
        import transformers

        self._load()
        config = self._model.config
        image_processor = self._processor.image_processor
        return {
            "engine": "pytorch",
            "engine_version": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                # Optional fast kernels for Qwen3.5's linear-attention layers; when
                # absent, transformers falls back to a plain PyTorch implementation.
                "flash-linear-attention": _version("flash-linear-attention"),
                "fla-core": _version("fla-core"),
                "causal-conv1d": _version("causal-conv1d"),
            },
            "model": self.model_id,
            "model_digest": _digest_with_adapter(
                getattr(config, "_commit_hash", None) or self.revision,
                self.adapter,
                merged=self.merge_adapter,
            ),
            "adapter": adapter_identity(self.adapter) if self.adapter is not None else None,
            "adapter_merged": self.merge_adapter,
            "architecture": getattr(config, "architectures", None),
            "license_first_line": _hf_license(self.model_id, self.revision),
            "dtype": "bfloat16",
            "attn_implementation": self.attn_implementation,
            "gpu": torch.cuda.get_device_name(0),
            "processor_size": dict(getattr(image_processor, "size", {}) or {}),
            "patch_size": getattr(image_processor, "patch_size", None),
            "merge_size": getattr(image_processor, "merge_size", None),
            "options": {"do_sample": False, "max_new_tokens": self.max_new_tokens},
            "precision": "bfloat16",
        }

    def generate(self, png: bytes, prompt: str) -> Generation:
        import io

        import torch
        from PIL import Image

        self._load()
        image = Image.open(io.BytesIO(png)).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
            }
        ]
        try:
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to(self._model.device)
            image_token = self._processor.tokenizer.convert_tokens_to_ids(
                self._processor.image_token
            )
            visual_tokens = int((inputs["input_ids"] == image_token).sum())
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                output = self._model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
                )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        except torch.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise BackendError(f"out of memory: {exc}") from exc
        prompt_length = inputs["input_ids"].shape[1]
        new = output[0, prompt_length:]
        eos = set(_as_list(self._model.generation_config.eos_token_id))
        truncated = len(new) >= self.max_new_tokens and int(new[-1]) not in eos
        text = self._processor.decode(new, skip_special_tokens=True)
        grid = inputs.get("image_grid_thw")
        return Generation(
            text=text,
            prompt_tokens=int(prompt_length),
            output_tokens=len(new),
            truncated=truncated,
            seconds=seconds,
            extra={
                "visual_tokens": visual_tokens,
                "image_grid_thw": grid[0].tolist() if grid is not None else None,
                "peak_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            },
        )

    def generate_batch(self, pngs: Sequence[bytes], prompt: str) -> list[Generation]:
        """P1.3 E0: one static batch (left padding), greedy, stops at `STOP_TOKENS`.

        `seconds` is the whole batch, processor included, synchronized at both ends.
        """
        import io

        import torch
        from PIL import Image

        self._load()
        tokenizer = self._processor.tokenizer
        tokenizer.padding_side = "left"
        stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS]
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": Image.open(io.BytesIO(png)).convert("RGB")},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            for png in pngs
        ]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            inputs = self._processor.apply_chat_template(
                conversations,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
                enable_thinking=False,
            ).to(self._model.device)
            with torch.inference_mode():
                output = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
        except torch.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise BackendError(f"out of memory at batch {len(pngs)}: {exc}") from exc
        seconds = time.perf_counter() - start
        width = inputs["input_ids"].shape[1]
        prompt_tokens = [int(n) for n in inputs["attention_mask"].sum(dim=1)]
        peak = round(torch.cuda.max_memory_allocated() / 2**20)
        results = []
        for kept, gen in batch_generations(
            output[:, width:].tolist(), set(stop_ids), self.max_new_tokens, prompt_tokens, seconds
        ):
            results.append(
                Generation(
                    text=self._processor.decode(kept, skip_special_tokens=True),
                    prompt_tokens=gen.prompt_tokens,
                    output_tokens=gen.output_tokens,
                    truncated=gen.truncated,
                    seconds=seconds,
                    extra={"batch_size": len(pngs), "peak_memory_mib": peak},
                )
            )
        return results


STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")  # P1.3: stop like vLLM (end of turn)


def batch_generations(
    rows: Sequence[Sequence[int]],
    stop_ids: set[int],
    max_new_tokens: int,
    prompt_tokens: Sequence[int],
    seconds: float,
) -> list[tuple[list[int], Generation]]:
    """Cut each generated row after its first stop token (kept in the count).

    Rows after a stop are filled with padding by batched `generate`; that tail
    is dropped. A row with no stop token after `max_new_tokens` is truncated.
    Returns the kept token ids (for decoding) and a Generation without text.
    """
    out = []
    for row, prompt in zip(rows, prompt_tokens, strict=True):
        ids = [int(t) for t in row]
        stop = next((i for i, t in enumerate(ids) if t in stop_ids), None)
        kept = ids if stop is None else ids[: stop + 1]
        truncated = stop is None and len(ids) >= max_new_tokens
        out.append(
            (
                kept,
                Generation(
                    text="",
                    prompt_tokens=prompt,
                    output_tokens=len(kept),
                    truncated=truncated,
                    seconds=seconds,
                ),
            )
        )
    return out


def load_student_model(
    model_id: str,
    *,
    revision: str | None = None,
    attn_implementation: str = "sdpa",
    adapter: Path | None = None,
    merge_adapter: bool = False,
) -> Any:
    """BF16 student on the CPU, its LoRA loaded (checked bit for bit) and optionally merged."""
    import torch
    from transformers import AutoModelForImageTextToText

    model: Any = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, attn_implementation=attn_implementation
    )
    if adapter is not None:
        # PEFT's own loader: transformers' `load_adapter` renames Qwen3.5 keys
        # (drops `language_model`) and silently leaves every LoRA weight at init.
        from peft import PeftModel
        from safetensors.torch import load_file

        adapter_identity(adapter)  # fails early on an incomplete adapter directory
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        saved = load_file(str(adapter / "adapter_model.safetensors"))
        problems = adapter_mismatches(dict(model.named_parameters()), saved)
        if problems:
            raise BackendError(f"adapter {adapter} did not load ({len(problems)}): {problems[:3]}")
        if merge_adapter:
            # W + B A in BF16; the result is a plain model without LoRA layers.
            model = model.merge_and_unload()
            left = [n for n, _ in model.named_parameters() if "lora_" in n]
            if left:
                raise BackendError(f"adapter {adapter} did not merge: {left[:3]}")
    elif merge_adapter:
        raise BackendError("merge_adapter needs an adapter")
    return model


def _as_list(value: Any) -> list[int]:
    if value is None:
        return []
    return [int(v) for v in value] if isinstance(value, list | tuple) else [int(value)]


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def adapter_identity(adapter: Path) -> dict[str, Any]:
    """Path and SHA-256 of a PEFT adapter's files; raises BackendError if one is missing."""
    import hashlib

    missing = [name for name in ADAPTER_FILES if not (adapter / name).is_file()]
    if missing:
        raise BackendError(f"adapter {adapter}: missing {', '.join(missing)}")
    hashes = {
        name: hashlib.sha256((adapter / name).read_bytes()).hexdigest() for name in ADAPTER_FILES
    }
    config = json.loads((adapter / "adapter_config.json").read_text())
    return {
        "path": str(adapter),
        "sha256": hashes,
        "base_model": config.get("base_model_name_or_path"),
        "peft_type": config.get("peft_type"),
        "r": config.get("r"),
    }


def adapter_mismatches(loaded: dict[str, Any], saved: dict[str, Any]) -> list[str]:
    """Saved LoRA tensors that are absent from, or differ in, the loaded model.

    PEFT saves `X.lora_A.weight` for the parameter `X.lora_A.default.weight`.
    An empty list means every saved tensor is in the model, bit for bit.
    """
    import torch

    problems = []
    for key, tensor in saved.items():
        name = key.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        )
        param = loaded.get(name)
        if param is None:
            problems.append(f"{key}: not in the model")
        elif not torch.equal(param.detach().cpu().to(tensor.dtype), tensor):
            problems.append(f"{key}: value differs")
    if not saved:
        problems.append("adapter holds no tensors")
    return problems


def _digest_with_adapter(
    base: str | None, adapter: Path | None, *, merged: bool = False
) -> str | None:
    """Base revision, plus the adapter weights hash when one is loaded (resume key).

    A merged adapter gives slightly different BF16 weights, so it is a different key.
    """
    if adapter is None:
        return base
    weights = adapter_identity(adapter)["sha256"]["adapter_model.safetensors"]
    return f"{base}+adapter:{weights}" + ("+merged" if merged else "")


def _version(distribution: str) -> str | None:
    """Installed version of a package, or None when it is not installed."""
    from importlib import metadata

    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _hf_license(model_id: str, revision: str | None) -> str | None:
    """`license:` from the model card front matter at that revision (None if unknown)."""
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model_id, "README.md", revision=revision)
    except Exception:
        return None
    with open(path, encoding="utf-8") as card:
        for line in card:
            if line.startswith("license:"):
                return line.split(":", 1)[1].strip()
    return None
