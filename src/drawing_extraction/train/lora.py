"""16-bit LoRA training of the student (spec docs/specs/p1-2-finetune.md, "Method").

Plain transformers + PEFT, batch 1 with gradient accumulation, gradient
checkpointing, BF16 base weights, LoRA weights in FP32. The loss covers the
answer tokens only: everything up to and including the assistant header is
masked. Images are resized with the same `resize_long_side` as at inference,
and the prompt is the one recorded in the dataset card.

Output directory:
  train.json      config, data card, versions, git commit, platform, command, result
  steps.jsonl     one line per optimizer step: loss, learning rate, seconds, peak memory
  val.jsonl       validation loss at each evaluation
  adapter/        final PEFT adapter (adapter_config.json, adapter_model.safetensors)
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from drawing_extraction.baseline import load_prompt, prompt_sha256

# Language-model projections that get LoRA. in_proj_a / in_proj_b (32 outputs
# each, linear-attention gates) are left out: tiny, and their shapes are the ones
# reported to break 4-bit exports.
LANGUAGE_TARGETS = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)
VISION_TARGETS = r"model\.visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2))"
IGNORE = -100


class TrainError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainConfig:
    dataset: Path
    output: Path
    model_id: str
    revision: str
    long_side: int = 2560
    rank: int = 16
    alpha: int = 16
    dropout: float = 0.0
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.03
    epochs: float = 1.0
    grad_accum: int = 8
    max_steps: int | None = None  # optimizer steps; caps epochs (probe)
    eval_every: int = 50  # optimizer steps
    val_limit: int = 50  # val sheets per evaluation
    vision_lora: bool = False
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def target_modules(vision_lora: bool) -> str:
    return f"({LANGUAGE_TARGETS}|{VISION_TARGETS})" if vision_lora else LANGUAGE_TARGETS


def lr_at(step: int, total: int, peak: float, warmup_ratio: float) -> float:
    """Linear warmup, then cosine decay to zero (step counts from 0)."""
    warmup = max(1, round(total * warmup_ratio))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def answer_labels(full_ids: list[int], prompt_ids: list[int]) -> list[int]:
    """Labels that train only on what follows the prompt (the assistant answer)."""
    n = len(prompt_ids)
    if full_ids[:n] != prompt_ids:
        raise TrainError("the prompt tokens are not a prefix of the full conversation")
    if len(full_ids) <= n:
        raise TrainError("no answer tokens after the prompt")
    return [IGNORE] * n + full_ids[n:]


def encode(processor: Any, png: bytes, prompt: str, target: str) -> dict[str, Any]:
    """Model inputs and labels for one (image, prompt, answer) example."""
    import io

    import torch
    from PIL import Image

    image = Image.open(io.BytesIO(png)).convert("RGB")
    user = {
        "role": "user",
        "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
    }
    assistant = {"role": "assistant", "content": [{"type": "text", "text": target}]}
    common = {
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
        "enable_thinking": False,
    }
    prompt_only = processor.apply_chat_template([user], add_generation_prompt=True, **common)
    full = processor.apply_chat_template([user, assistant], add_generation_prompt=False, **common)
    labels = answer_labels(full["input_ids"][0].tolist(), prompt_only["input_ids"][0].tolist())
    full["labels"] = torch.tensor([labels])
    return dict(full)


def answer_span(labels: list[int]) -> int:
    """Number of answer tokens; they must form one block at the end of the sequence."""
    n = sum(1 for label in labels if label != IGNORE)
    if n == 0 or any(label == IGNORE for label in labels[-n:]):
        raise TrainError("answer tokens are not one block at the end of the sequence")
    return n


def answer_loss(model: Any, batch: dict[str, Any]) -> Any:
    """Mean cross-entropy over the answer tokens, computing logits only where needed.

    Full-sequence logits (≈ 6k tokens x 248k vocabulary in FP32 ≈ 5.7 GiB) do not
    fit next to the model; the answer is the last `n` tokens, so the logits of the
    last `n + 1` positions (each predicting the next token) are enough.
    """
    import torch

    labels = batch["labels"]
    n = answer_span(labels[0].tolist())
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**inputs, logits_to_keep=n + 1).logits  # positions L-n-1 .. L-1
    predicted = logits[:, :-1, :].float()  # positions L-n-1 .. L-2 predict tokens L-n .. L-1
    target = labels[:, -n:]
    return torch.nn.functional.cross_entropy(
        predicted.reshape(-1, predicted.shape[-1]), target.reshape(-1)
    )


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def train(
    config: TrainConfig,
    provenance: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from drawing_extraction.baseline.backends import _version
    from drawing_extraction.baseline.image import resize_long_side

    if (config.output / "train.json").exists():
        raise TrainError(f"{config.output} already holds a training run")
    if not torch.cuda.is_available():
        raise TrainError("CUDA is not available")
    card = json.loads((config.dataset / "dataset.json").read_text())
    prompt = load_prompt(card["prompt"])
    if prompt_sha256(prompt) != card["prompt_sha256"]:
        raise TrainError("the dataset was built for a different prompt text")
    train_rows = _jsonl(config.dataset / "train.jsonl")
    val_rows = _jsonl(config.dataset / "val.jsonl")[: config.val_limit]

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    processor = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call,unused-ignore]
        config.model_id, revision=config.revision
    )
    base: Any = AutoModelForImageTextToText.from_pretrained(
        config.model_id, revision=config.revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    base.to("cuda")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lora = LoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=target_modules(config.vision_lora),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model: Any = get_peft_model(base, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=0.0, fused=True)

    def example(row: dict[str, Any]) -> dict[str, Any]:
        png = resize_long_side((config.dataset / row["image"]).read_bytes(), config.long_side)
        batch = encode(processor, png, prompt, row["target"])
        return {k: v.to("cuda") if hasattr(v, "to") else v for k, v in batch.items()}

    def validate() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for row in val_rows:
                losses.append(float(answer_loss(model, example(row))))
        model.train()
        return sum(losses) / len(losses)

    steps_per_epoch = len(train_rows) // config.grad_accum
    total = int(steps_per_epoch * config.epochs)
    if config.max_steps is not None:
        total = min(total, config.max_steps)
    if total < 1:
        raise TrainError("fewer training examples than one optimizer step")

    config.output.mkdir(parents=True, exist_ok=True)
    header = {
        "kind": "lora-train",
        "config": {**asdict(config), "dataset": str(config.dataset), "output": str(config.output)},
        "target_modules": target_modules(config.vision_lora),
        "trainable_parameters": trainable,
        "optimizer_steps": total,
        "dataset_card": card,
        "versions": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "peft": _version("peft"),
            "flash-linear-attention": _version("flash-linear-attention"),
            "fla-core": _version("fla-core"),
            "causal-conv1d": _version("causal-conv1d"),
        },
        "gpu": torch.cuda.get_device_name(0),
        **(provenance or {}),
    }
    (config.output / "train.json").write_text(
        json.dumps(header, indent=2, ensure_ascii=False) + "\n"
    )

    order: list[int] = []
    model.train()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    best_val = math.inf
    with (
        (config.output / "steps.jsonl").open("w") as steps_log,
        (config.output / "val.jsonl").open("w") as val_log,
    ):
        for step in range(total):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, total, config.learning_rate, config.warmup_ratio)
            step_start = time.perf_counter()
            loss_sum = 0.0
            tokens = 0
            for _ in range(config.grad_accum):
                if not order:
                    order = list(range(len(train_rows)))
                    random.shuffle(order)
                batch = example(train_rows[order.pop()])
                loss = answer_loss(model, batch) / config.grad_accum
                loss.backward()
                loss_sum += float(loss)
                tokens += int((batch["labels"] != IGNORE).sum())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            row = {
                "step": step + 1,
                "loss": round(loss_sum, 5),
                "lr": optimizer.param_groups[0]["lr"],
                "answer_tokens": tokens,
                "seconds": round(time.perf_counter() - step_start, 3),
                "peak_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            }
            steps_log.write(json.dumps(row) + "\n")
            steps_log.flush()
            if progress:
                progress(f"step {step + 1}/{total} loss {loss_sum:.4f} {row['seconds']} s")
            last = step + 1 == total
            if (step + 1) % config.eval_every == 0 or last:
                val_loss = validate()
                val_log.write(json.dumps({"step": step + 1, "val_loss": round(val_loss, 5)}) + "\n")
                val_log.flush()
                if val_loss < best_val:
                    best_val = val_loss
                    model.save_pretrained(str(config.output / "adapter"))
                if progress:
                    progress(f"val loss {val_loss:.4f} (best {best_val:.4f})")
    result = {
        "optimizer_steps_done": total,
        "best_val_loss": best_val,
        "adapter": "adapter/ (lowest val loss)",
        "seconds": round(time.perf_counter() - started, 1),
        "peak_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20),
    }
    header["result"] = result
    (config.output / "train.json").write_text(
        json.dumps(header, indent=2, ensure_ascii=False) + "\n"
    )
    return result
