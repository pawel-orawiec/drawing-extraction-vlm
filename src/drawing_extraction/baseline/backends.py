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
from dataclasses import dataclass, field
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
