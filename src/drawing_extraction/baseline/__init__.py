"""P1.1 baseline harness: prompt, image sizing, model backends, parsing, runs."""

from __future__ import annotations

import hashlib
from importlib import resources

HARNESS_VERSION = "0.1.0"
DEFAULT_PROMPT = "extract-v3"


def load_prompt(name: str = DEFAULT_PROMPT) -> str:
    return (resources.files(__package__) / "prompts" / f"{name}.txt").read_text(encoding="utf-8")


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
