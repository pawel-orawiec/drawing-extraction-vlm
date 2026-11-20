"""Model text -> prediction object (spec P1.1, "Prompt, decoding and parsing").

Fixed rule, identical for every model: drop one leading `<think>...</think>`
block, strip surrounding whitespace, strip one surrounding Markdown code fence,
then `json.loads`. The result must be a JSON object. Anything else is an
invalid prediction; nothing is repaired or searched for.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_THINK = re.compile(r"\A\s*<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"\A```[A-Za-z]*[ \t]*\n(.*)\n```\Z", re.DOTALL)


@dataclass(frozen=True)
class Parsed:
    record: dict[str, Any] | None
    error: str | None


def parse_output(text: str) -> Parsed:
    body = _THINK.sub("", text, count=1).strip()
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group(1).strip()
    if not body:
        return Parsed(None, "empty output")
    try:
        value = json.loads(body)
    except json.JSONDecodeError as exc:
        return Parsed(None, f"not JSON: {exc.msg} at line {exc.lineno} column {exc.colno}")
    if not isinstance(value, dict):
        return Parsed(None, f"JSON {type(value).__name__}, expected an object")
    return Parsed(value, None)
