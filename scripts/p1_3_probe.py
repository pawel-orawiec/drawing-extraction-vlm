"""P1.3 probe client: N dev sheets through a running vLLM server (spec P1.3, acceptance).

Checks the prompt token count against the PyTorch run and counts byte-identical
answers against the frozen-student dev run. Not a benchmark: no timing claims.
Usage: uv run python scripts/p1_3_probe.py URL MODEL N OUT.json
"""

from __future__ import annotations

import base64
import json
import sys
import urllib.request
from pathlib import Path

from drawing_extraction.baseline import load_prompt
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.evaluate import load_benchmark

BENCH = Path("build/benchmarks/p1.0-dev")
E0 = Path("artifacts/p1.2/dev/qwen3.5-2b-r1-merged/2560")


def main() -> int:
    url, model, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
    prompt = load_prompt("extract-v3")
    sheets = [s.sheet_id for s in load_benchmark(BENCH, split="dev").sheets][:n]
    lines = (E0 / "sheets.jsonl").read_text().splitlines()
    e0 = {json.loads(line)["sheet_id"]: json.loads(line) for line in lines}
    rows = []
    for sid in sheets:
        png = resize_long_side((BENCH / "sheets" / sid / "sheet.png").read_bytes(), 2560)
        body = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64," + base64.b64encode(png).decode()
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 4096,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            url + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            answer = json.load(resp)
        text = answer["choices"][0]["message"]["content"]
        ref = (E0 / "raw" / f"{sid}.txt").read_text()
        rows.append(
            {
                "sheet_id": sid,
                "prompt_tokens": answer["usage"]["prompt_tokens"],
                "e0_prompt_tokens": e0[sid]["prompt_tokens"],
                "output_tokens": answer["usage"]["completion_tokens"],
                "e0_output_tokens": e0[sid]["output_tokens"],
                "finish_reason": answer["choices"][0]["finish_reason"],
                "identical_to_e0": text == ref,
                "same_after_strip": text.strip() == ref.strip(),
                "text": text,
            }
        )
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "text"}), flush=True)
    summary = {
        "sheets": len(rows),
        "prompt_tokens_match": all(r["prompt_tokens"] == r["e0_prompt_tokens"] for r in rows),
        "identical_to_e0": sum(r["identical_to_e0"] for r in rows),
        "same_after_strip": sum(r["same_after_strip"] for r in rows),
    }
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary))
    return 0 if summary["prompt_tokens_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
