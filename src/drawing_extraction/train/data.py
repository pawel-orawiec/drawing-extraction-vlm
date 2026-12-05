"""Training data for P1.2 (spec docs/specs/p1-2-finetune.md, "Training data").

Synthetic `train` sheets of the seen template, labelled by the generator. Each
drawing is written clean (level 0) and at one degraded level (1 + i mod 3), as
in the frozen benchmark. Two disjoint seed ranges: `train` and a small `val`
slice for loss curves and early stopping.

Output directory:
  dataset.json   data card: provenance, seeds, prompt, target format, counts, guard result
  train.jsonl    one example per sheet: sheet_id, image path, target text, level, cluster
  val.jsonl      same, for the validation slice
  records/, sheets/   as written by the generator

The contamination guard compares against the frozen lock: no training seed of a
template may be in the lock, and no training record/PDF/PNG hash may equal a
frozen one. Any hit aborts before the JSONL files are written.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drawing_extraction import SCHEMA_VERSION
from drawing_extraction.baseline import DEFAULT_PROMPT, load_prompt, prompt_sha256
from drawing_extraction.synth import GENERATOR_VERSION
from drawing_extraction.synth.freeze import FreezeError, _produce

DATASET_FORMAT = "p1.2-train-v1"
TEMPLATE = "iso_a3_v1"
FIRST_TRAIN_SEED = 1_000_000
TARGET_FORMAT = (
    "record as compact JSON: json.dumps(record, ensure_ascii=False, separators=(',', ':'))"
)


class DataError(RuntimeError):
    pass


@dataclass(frozen=True)
class DataConfig:
    output: Path
    lock: Path
    drawings: int
    val_drawings: int = 100
    first_seed: int = FIRST_TRAIN_SEED
    prompt: str = DEFAULT_PROMPT
    jobs: int = 1
    # Spec P1.2r candidate (a): a train-only template mixed into `train` (not `val`),
    # its seeds starting at `first_seed` like the main template's.
    extra_template: str | None = None
    extra_drawings: int = 0


def target_text(record: dict[str, Any]) -> str:
    """The exact answer the model is trained to produce for one sheet."""
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def seed_ranges(config: DataConfig) -> dict[str, range]:
    train = range(config.first_seed, config.first_seed + config.drawings)
    val = range(train.stop, train.stop + config.val_drawings)
    return {"train": train, "val": val}


def extra_seeds(config: DataConfig) -> range:
    return range(config.first_seed, config.first_seed + config.extra_drawings)


def _jobs(config: DataConfig) -> Iterator[tuple[str, str, int, tuple[int, ...]]]:
    """(part, template, seed, levels) per drawing; the level rule restarts in each part."""
    for part, seeds in seed_ranges(config).items():
        for i, seed in enumerate(seeds):
            yield part, TEMPLATE, seed, (0, 1 + i % 3)
    if config.extra_template is not None:
        for i, seed in enumerate(extra_seeds(config)):
            yield "train", config.extra_template, seed, (0, 1 + i % 3)


def _make(
    part: str, template: str, seed: int, levels: tuple[int, ...], output: str
) -> dict[str, Any]:
    base = {"part": part, "template": template, "seed": seed}
    try:
        rows = _produce("train", template, seed, levels, output)
    except FreezeError as exc:  # a text-layer failure drops the drawing, recorded
        return {**base, "failed": str(exc), "rows": []}
    return {**base, "failed": None, "rows": rows}


def contamination(lock: dict[str, Any], results: list[dict[str, Any]]) -> list[str]:
    """Overlap between produced training data and the frozen lock (must be empty)."""
    frozen_seeds = {(s["template"], s["seed"]) for s in lock["sheets"]}
    frozen_hashes = {h for s in lock["sheets"] for h in s["sha256"].values()}
    problems = []
    for result in results:
        template = result.get("template", TEMPLATE)
        if (template, result["seed"]) in frozen_seeds:
            problems.append(f"seed {result['seed']} of {template} is in the frozen lock")
        for row in result["rows"]:
            for kind, digest in row["sha256"].items():
                if digest in frozen_hashes:
                    problems.append(f"{row['sheet_id']}: {kind} hash equals a frozen sheet")
    return problems


def build(config: DataConfig, provenance: dict[str, Any] | None = None) -> dict[str, Any]:
    if config.drawings < 1 or config.val_drawings < 1:
        raise DataError("need at least one train and one val drawing")
    if (config.extra_template is None) != (config.extra_drawings == 0):
        raise DataError("an extra template needs extra drawings, and the reverse")
    if (config.output / "dataset.json").exists():
        raise DataError(f"{config.output} already holds a dataset")
    lock = json.loads(config.lock.read_text())
    jobs = list(_jobs(config))
    output = str(config.output)
    config.output.mkdir(parents=True, exist_ok=True)
    if config.jobs <= 1:
        results = [_make(*job, output) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=config.jobs) as pool:
            results = [f.result() for f in [pool.submit(_make, *job, output) for job in jobs]]

    problems = contamination(lock, results)
    if problems:
        raise DataError(f"contamination guard failed ({len(problems)}): {problems[:5]}")

    counts: dict[str, int] = {}
    for part in ("train", "val"):
        with (config.output / f"{part}.jsonl").open("w") as out:
            for result in results:
                if result["part"] != part:
                    continue
                for row in result["rows"]:
                    sid = row["sheet_id"]
                    record = json.loads((config.output / "records" / f"{sid}.json").read_text())
                    example = {
                        "sheet_id": sid,
                        "image": f"sheets/{sid}/sheet.png",
                        "target": target_text(record),
                        "degradation_level": row["manifest"]["degradation_level"],
                        "cluster": row["manifest"]["cluster"],
                        "sha256": row["sha256"],
                    }
                    out.write(json.dumps(example, ensure_ascii=False) + "\n")
                    counts[part] = counts.get(part, 0) + 1
    ranges = seed_ranges(config)
    card = {
        "dataset_format": DATASET_FORMAT,
        "source": "synthetic",
        "license": "generated by this repository's synthetic generator; no third-party content",
        "generator_version": GENERATOR_VERSION,
        "schema_version": SCHEMA_VERSION,
        "template": TEMPLATE,
        "seeds": {part: [r.start, r.stop] for part, r in ranges.items()},
        "level_rule": "drawing i of a part: level 0 and level 1 + i mod 3",
        "prompt": config.prompt,
        "prompt_sha256": prompt_sha256(load_prompt(config.prompt)),
        "target_format": TARGET_FORMAT,
        "sheets": counts,
        "failed_drawings": [
            {"part": r["part"], "template": r["template"], "seed": r["seed"], "error": r["failed"]}
            for r in results
            if r["failed"]
        ],
        "contamination_guard": {
            "lock": str(config.lock),
            "lock_benchmark_version": lock.get("benchmark_version"),
            "seed_overlap": 0,
            "hash_overlap": 0,
        },
        **(
            {
                "extra_template": {
                    "template": config.extra_template,
                    "part": "train",
                    "seeds": [extra_seeds(config).start, extra_seeds(config).stop],
                    "level_rule": "as above, counted within the extra template",
                }
            }
            if config.extra_template is not None
            else {}
        ),
        **(provenance or {}),
    }
    (config.output / "dataset.json").write_text(
        json.dumps(card, indent=2, ensure_ascii=False) + "\n"
    )
    return card
