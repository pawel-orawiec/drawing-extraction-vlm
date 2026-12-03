"""Two-labeller workflow for the human slice (spec P1.0f, "Labelling method").

Label A (Claude) and label B (a GPT model through the Codex CLI) see the same
images and the same instructions; this module makes those images, runs label
B, wraps both labels with their metadata, and compares them item by item with
the evaluator's own canonical keys.
"""

from __future__ import annotations

import io
import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from drawing_extraction import textlayer
from drawing_extraction.evaluate import ITEM_KEYS
from drawing_extraction.human import DATA_DIR, HumanSliceError, sha256
from drawing_extraction.normalize import normalize_text
from drawing_extraction.schema import ground_truth_errors, schema_errors

INSTRUCTIONS_FILE = DATA_DIR / "labelling-instructions.md"
LABELS_DIR = DATA_DIR / "labels"
LABELLERS = ("claude", "gpt")
LIST_FIELDS = ("dimensions", "gdt", "datums", "surface_finish", "bom")
TITLE_BLOCK_FIELDS = (
    "drawing_number",
    "title",
    "revision",
    "material",
    "scale",
    "units",
    "general_tolerance",
    "sheet",
    "date",
)
OVERVIEW_LONG_SIDE = 1568
TILE_TARGET = 1300
TILE_OVERLAP = 120
GPT_MODEL = "gpt-6.2-sol"
GPT_EFFORT = "high"
GPT_PROMPT = (
    "Label the attached drawing sheet. Follow these instructions exactly; "
    "answer with the JSON object only.\n\n"
)


# --- images ---------------------------------------------------------------------


def _png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=6)
    return out.getvalue()


def _cuts(length: int) -> list[tuple[int, int]]:
    n = max(1, math.ceil((length - TILE_OVERLAP) / (TILE_TARGET - TILE_OVERLAP)))
    size = math.ceil((length + (n - 1) * TILE_OVERLAP) / n)
    starts = [round(i * (length - size) / (n - 1)) if n > 1 else 0 for i in range(n)]
    return [(s, min(length, s + size)) for s in starts]


def sheet_images(png: bytes) -> dict[str, bytes]:
    """`overview.png` plus overlapping full-resolution tiles, deterministically."""
    image = Image.open(io.BytesIO(png))
    image.load()
    width, height = image.size
    scale = OVERVIEW_LONG_SIDE / max(width, height)
    overview = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    images = {"overview.png": _png(overview)}
    for r, (top, bottom) in enumerate(_cuts(height), start=1):
        for c, (left, right) in enumerate(_cuts(width), start=1):
            images[f"tile-r{r}-c{c}.png"] = _png(image.crop((left, top, right, bottom)))
    return images


def write_sheet_images(png: bytes, directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, data in sheet_images(png).items():
        (directory / name).write_bytes(data)
        hashes[name] = sha256(data)
    return hashes


# --- labels ---------------------------------------------------------------------


def parse_answer(text: str) -> dict[str, Any]:
    """The labeller's answer: {"record", "unscored", "notes"}; a fence is tolerated."""
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        answer = json.loads(body)
    except json.JSONDecodeError as error:
        raise HumanSliceError(f"answer is not JSON: {error}") from error
    if not isinstance(answer, dict) or set(answer) != {"record", "unscored", "notes"}:
        raise HumanSliceError("answer must be an object with keys record, unscored, notes")
    if not isinstance(answer["unscored"], list) or not all(
        isinstance(item, str) for item in answer["unscored"]
    ):
        raise HumanSliceError("unscored must be a list of strings")
    if not isinstance(answer["notes"], str):
        raise HumanSliceError("notes must be a string")
    return answer


def record_problems(record: object) -> list[str]:
    return schema_errors(record) or ground_truth_errors(record)


def label_file(
    sheet_id: str,
    labeller: str,
    answer: Mapping[str, Any],
    *,
    model: str,
    images: Mapping[str, str],
    instructions_sha256: str,
    run: Mapping[str, Any],
) -> dict[str, Any]:
    if labeller not in LABELLERS:
        raise HumanSliceError(f"unknown labeller {labeller!r}")
    return {
        "sheet_id": sheet_id,
        "labeller": labeller,
        "model": model,
        "instructions_sha256": instructions_sha256,
        "images": dict(images),
        "run": dict(run),
        "problems": record_problems(answer["record"]),
        "record": answer["record"],
        "unscored": answer["unscored"],
        "notes": answer["notes"],
    }


def _commands_run(events: str) -> int:
    """Shell or file tool calls in a `codex exec --json` event stream."""
    count = 0
    for line in events.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") if isinstance(event, dict) else None
        if (
            event.get("type") == "item.started"
            and isinstance(item, dict)
            and item.get("type") not in {"agent_message", "reasoning"}
        ):
            count += 1
    return count


def run_gpt(
    image_dir: Path, instructions: str, *, model: str = GPT_MODEL, effort: str = GPT_EFFORT
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Label B: `codex exec` in an empty directory, read-only, images attached.

    Refuses the answer if the model ran any command (it must use the images only).
    """
    images = sorted(image_dir.glob("*.png"))
    version = subprocess.run(
        ["codex", "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="dx-label-") as work:
        last = Path(work) / "answer.txt"
        command = [
            "codex", "exec", "-m", model, "-c", f'model_reasoning_effort="{effort}"',
            "-s", "read-only", "-C", work, "--skip-git-repo-check", "--ephemeral",
            "--json", "-o", str(last),
        ]  # fmt: skip
        for image in images:
            command += ["-i", str(image)]
        started = datetime.now(UTC).isoformat(timespec="seconds")
        done = subprocess.run(
            [*command, "--", GPT_PROMPT + instructions],  # `-i` takes several values
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0 or not last.exists():
            raise HumanSliceError(f"codex exec failed ({done.returncode}): {done.stderr[-2000:]}")
        text = last.read_text()
    commands = _commands_run(done.stdout)
    if commands:
        raise HumanSliceError(f"label B ran {commands} command(s); answer refused")
    run = {
        "tool": version,
        "effort": effort,
        "sandbox": "read-only, empty working directory",
        "commands_run": commands,
        "started": started,
        "argv": [
            ("<workdir>" + part[len(work) :]) if part.startswith(work) else part for part in command
        ],
    }
    return parse_answer(text), run


# --- comparison -----------------------------------------------------------------


def _key(field: str, item: Any) -> Hashable:
    return ITEM_KEYS[field](item)


def compare(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """Item-by-item agreement of two records with the evaluator's canonical keys.

    Returns the agreed record (items both labellers gave, as many times as both
    gave them; title-block fields where both agree, else null) and the list of
    disagreements, each with label A's and label B's side.
    """
    agreed: dict[str, Any] = {"schema_version": a["schema_version"], "title_block": {}}
    disagreements: list[dict[str, Any]] = []
    for name in TITLE_BLOCK_FIELDS:
        va, vb = a["title_block"][name], b["title_block"][name]
        same = (va is None and vb is None) or (
            va is not None and vb is not None and normalize_text(va) == normalize_text(vb)
        )
        agreed["title_block"][name] = va if same else None
        if not same:
            disagreements.append({"field": f"title_block.{name}", "a": va, "b": vb})
    for field in LIST_FIELDS:
        ka = Counter(_key(field, item) for item in a[field])
        kb = Counter(_key(field, item) for item in b[field])
        both = ka & kb
        agreed[field] = []
        left = Counter(both)
        for item in a[field]:
            key = _key(field, item)
            if left[key]:
                agreed[field].append(item)
                left[key] -= 1
        only_a, only_b = ka - kb, kb - ka
        for side, only, items in (("a", only_a, a[field]), ("b", only_b, b[field])):
            pending = Counter(only)
            for item in items:
                key = _key(field, item)
                if pending[key]:
                    pending[key] -= 1
                    disagreements.append(
                        {"field": field, side: item, "a" if side == "b" else "b": None}
                    )
    return {"agreed": agreed, "disagreements": disagreements}


def summary(results: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    agreed = sum(
        sum(len(r["agreed"][f]) for f in LIST_FIELDS)
        + sum(v is not None for v in r["agreed"]["title_block"].values())
        for r in results
    )
    return {
        "sheets": len(results),
        "agreed_items": agreed,
        "disagreements": sum(len(r["disagreements"]) for r in results),
    }


# --- text-layer check (adapted to real CAD exports, spec P1.0f step 7) ----------

_UNITS_PATTERN = {
    "mm": r"(?i)\bmm\b|MILLIMET(?:RE|ER)S?",
    "in": r"(?i)\bin\.?(?![a-z])|INCH(?:ES)?",
}


def textlayer_problems(record: Mapping[str, Any], pdf: bytes) -> list[str]:
    """`drawing-textlayer-check` with two needles adapted to these sheets.

    - `units` is confirmed by the units word the sheet prints ("MILLIMETRES").
    - `general_tolerance` is confirmed token by token: a CAD table cell is its
      own text object, so the whole string never occurs as one run.
    Every other needle, and every forbidden needle, is unchanged.
    """
    text = textlayer.extract_text(pdf)
    report = textlayer.check_text(dict(record), text)
    adapted = ("/title_block/units ", "/title_block/general_tolerance ")
    problems = [e for e in report.errors() if not any(a in e for a in adapted)]
    units = record["title_block"]["units"]
    if units is not None and not re.search(_UNITS_PATTERN[units], text):
        problems.append(f"missing: /title_block/units {units!r} (no units word)")
    general = record["title_block"]["general_tolerance"]
    if general is not None:
        need = Counter(normalize_text(general).split(" "))
        have = Counter(text.split())
        short = need - have
        if short:
            problems.append(
                f"missing: /title_block/general_tolerance tokens {sorted(short.elements())}"
            )
    return problems


# --- files ------------------------------------------------------------------------

CLAUDE_MODEL = "claude-opus-5-5"


def label_path(labeller: str, sheet_id: str) -> Path:
    return LABELS_DIR / labeller / f"{sheet_id}.json"


def write_label(path: Path, label: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(label, indent=1, ensure_ascii=False) + "\n")


def compare_sheet(sheet_id: str, sheet_dir: Path) -> dict[str, Any]:
    """Compare labels A and B of one sheet; text-layer check of the agreed items.

    Label A must be a valid record. Label B may carry schema problems: an
    invalid item can never equal a valid one, so it surfaces as a
    disagreement for the owner (spec step 6) and is never agreed; the
    problems are reported with the result.
    """
    labels = {who: json.loads(label_path(who, sheet_id).read_text()) for who in LABELLERS}
    if labels["claude"]["problems"]:
        raise HumanSliceError(f"{sheet_id}: label A is not a valid record")
    result = compare(labels["claude"]["record"], labels["gpt"]["record"])
    if record_problems(result["agreed"]):
        raise HumanSliceError(f"{sheet_id}: the agreed record is not valid")
    result["problems"] = {who: labels[who]["problems"] for who in LABELLERS}
    pdf = sheet_dir / "sheet.pdf"
    result["textlayer"] = (
        textlayer_problems(result["agreed"], pdf.read_bytes()) if pdf.exists() else None
    )
    result["sheet_id"] = sheet_id
    result["unscored"] = {who: labels[who]["unscored"] for who in LABELLERS}
    result["notes"] = {who: labels[who]["notes"] for who in LABELLERS}
    return result


# --- final record (agreed items + owner decisions) -------------------------------

ADJUDICATION_FILE = DATA_DIR / "adjudication.jsonl"
RECORDS_DIR = DATA_DIR / "records"
UNSCORED_DIR = DATA_DIR / "unscored"


def _entry_key(field: str, a: Any, b: Any) -> str:
    return json.dumps([field, a, b], sort_keys=True, ensure_ascii=False)


def final_record(
    result: Mapping[str, Any], adjudications: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The ground-truth record of one sheet: the agreed record plus the owner's decisions.

    Every disagreement must have exactly one decision and every decision must
    match a disagreement. A decision's `value` is what enters the record: the
    item (or title-block value) to add, or `null` for nothing. The result must
    be canonical ground truth.
    """
    sheet_id = result["sheet_id"]
    decided: dict[str, list[Mapping[str, Any]]] = {}
    for entry in adjudications:
        if entry["sheet_id"] == sheet_id:
            decided.setdefault(_entry_key(entry["field"], entry["a"], entry["b"]), []).append(entry)
    record: dict[str, Any] = json.loads(json.dumps(result["agreed"]))
    open_items = []
    for d in result["disagreements"]:
        entries = decided.get(_entry_key(d["field"], d["a"], d["b"]))
        if not entries:
            open_items.append(d["field"])
            continue
        value = entries.pop(0)["value"]
        if d["field"].startswith("title_block."):
            record["title_block"][d["field"].split(".", 1)[1]] = value
        elif value is not None:
            record[d["field"]].append(value)
    if open_items:
        raise HumanSliceError(f"{sheet_id}: {len(open_items)} disagreements not adjudicated")
    unmatched = sum(len(v) for v in decided.values())
    if unmatched:
        raise HumanSliceError(f"{sheet_id}: {unmatched} decisions match no disagreement")
    errors = ground_truth_errors(record)
    if errors:
        raise HumanSliceError(f"{sheet_id}: final record is not canonical ground truth: {errors}")
    return record


def read_adjudications(path: Path = ADJUDICATION_FILE) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --- model sample check (spec P1.0f step 8, amended 2026-12-03) ------------------

CHECKS_DIR = DATA_DIR / "checks"
CHECKERS: dict[str, tuple[str, str]] = {
    "opus": ("claude-opus-5-5", "medium"),
    "sol": ("gpt-6.2-sol", "medium"),
    "neon": ("gemini-4-neon-medium", "medium"),
}
VERDICTS = ("correct", "wrong", "unsure")
OWNER_RULES = (
    "- A thread's tolerance class stays in thread_designation as printed "
    '("M8x1.00 6H"); it is never a fit.\n'
    "- A value repeated inside a note or hole callout (for example the "
    '"Ø112.00" in "EQ SPACED ON Ø112.00 PCD") is note text, not a dimension.\n'
)
_GDT_NAMES = {
    "circular_runout": "circular runout (one arrow)",
    "total_runout": "total runout (two arrows)",
}


def _signed(x: str) -> str:
    return x if x == "0" or x.startswith("-") else f"+{x}"


def _tolerance_text(t: Mapping[str, Any] | None) -> str:
    if t is None:
        return ""
    if t["type"] == "symmetric":
        return f" ±{t['value']}"
    if t["type"] == "deviation":
        return f" {_signed(t['upper'])}/{_signed(t['lower'])}"
    if t["type"] == "limits":
        return f" (limits {t['max']} / {t['min']})"
    return f" {t['designation']}"


def check_lines(record: Mapping[str, Any]) -> list[str]:
    """Every scored item of a record as one numbered-able line, in a fixed order."""
    lines = []
    for name in TITLE_BLOCK_FIELDS:
        value = record["title_block"][name]
        lines.append(f"title block {name}: {'not on sheet' if value is None else value}")
    prefix = {"diameter": "Ø", "radius": "R"}
    for d in record["dimensions"]:
        count = f"{d['count']}x " if d["count"] > 1 else ""
        if d["kind"] == "thread":
            body = str(d["thread_designation"])
        elif d["kind"] == "chamfer":
            body = f"{d['nominal']} x {d['angle']}°"
        else:
            body = (
                prefix.get(d["kind"], "") + d["nominal"] + ("°" if d["kind"] == "angular" else "")
            )
        lines.append(f"dimension ({d['kind']}): {count}{body}{_tolerance_text(d['tolerance'])}")
    for g in record["gdt"]:
        zone = "Ø" if g["diameter_zone"] else ""
        mc = f" ({g['material_condition']})" if g["material_condition"] else ""
        datums = "".join(f" | {x}" for x in g["datums"])
        name = _GDT_NAMES.get(g["characteristic"], g["characteristic"].replace("_", " "))
        lines.append(f"tolerance frame: {name} | {zone}{g['tolerance']}{mc}{datums}")
    lines += [f"datum feature symbol: {x}" for x in record["datums"]]
    for s in record["surface_finish"]:
        count = f"{s['count']}x " if s["count"] > 1 else ""
        lines.append(f"surface finish: {count}{s['parameter']} {s['value']}")
    for b in record["bom"]:
        fields = (b["item"], b["part_number"], b["description"], b["quantity"], b["material"])
        lines.append("parts list row: " + " | ".join("—" if f is None else str(f) for f in fields))
    return lines


def check_prompt(lines: Sequence[str], unscored: Sequence[str], instructions: str) -> str:
    numbered = "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))
    left_out = "\n".join(f"- {u}" for u in unscored) or "- (none)"
    return (
        "You are checking a finished label of one engineering drawing sheet against the "
        "sheet itself. Do not relabel the sheet: check each line below.\n\n"
        "The images of the sheet are overview.png (whole sheet, scaled down) and "
        "tile-rR-cC.png (full resolution, overlapping tiles). Use these images only: do not "
        "open any other file, run any command or search anything.\n\n"
        f"## Label to check ({len(lines)} lines)\n\n{numbered}\n\n"
        "## Printed but deliberately not labelled (not missing)\n\n"
        f"{left_out}\n\n"
        "## Task\n\n"
        "1. For every numbered line give a verdict: `correct` if the sheet prints exactly "
        "this (value, tolerance, count, kind, symbol, datum letters, as the labelling "
        "instructions below require), `wrong` if not, `unsure` if you cannot tell. A title-"
        "block line `not on sheet` is correct when the field is absent, blank, hidden or an "
        "unfilled placeholder. A note is required for every wrong or unsure line: say what "
        "the sheet shows and where.\n"
        "2. List every item the instructions say to label that is printed on the sheet but "
        "missing from the label, with where it is. Count duplicates: if the sheet prints a "
        "value twice and the label lists it once, one is missing.\n\n"
        "Answer with one JSON object and nothing else:\n"
        '{"items": [{"n": 1, "verdict": "correct", "note": ""}, ...], '
        '"missing": [{"item": "short description as printed", "where": "view / position"}], '
        '"notes": ""}\n'
        f"`items` has every n from 1 to {len(lines)} exactly once.\n\n"
        "## Labelling instructions the label follows\n\n"
        f"{instructions}\n\n## Owner rules added after the instructions\n\n{OWNER_RULES}"
    )


def parse_check(text: str, n_lines: int) -> dict[str, Any]:
    """A checker's answer; refused unless every line has exactly one valid verdict."""
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        answer = json.loads(body)
    except json.JSONDecodeError as error:
        raise HumanSliceError(f"check answer is not JSON: {error}") from error
    if not isinstance(answer, dict) or set(answer) != {"items", "missing", "notes"}:
        raise HumanSliceError("check answer must have keys items, missing, notes")
    items = answer["items"]
    if not isinstance(items, list):
        raise HumanSliceError("items must be a list")
    numbers = [i.get("n") for i in items if isinstance(i, dict)]
    if len(numbers) != len(items) or sorted(n for n in numbers if isinstance(n, int)) != list(
        range(1, n_lines + 1)
    ):
        raise HumanSliceError(f"check answer must give each line 1..{n_lines} exactly once")
    for item in items:
        if item.get("verdict") not in VERDICTS or not isinstance(item.get("note", ""), str):
            raise HumanSliceError(f"line {item.get('n')}: bad verdict or note")
    missing = answer["missing"]
    if not isinstance(missing, list) or not all(
        isinstance(m, dict) and isinstance(m.get("item"), str) for m in missing
    ):
        raise HumanSliceError("missing must be a list of {item, where}")
    if not isinstance(answer["notes"], str):
        raise HumanSliceError("notes must be a string")
    return {
        "items": sorted(
            ({"n": i["n"], "verdict": i["verdict"], "note": i.get("note", "")} for i in items),
            key=lambda i: i["n"],
        ),
        "missing": [{"item": m["item"], "where": str(m.get("where", ""))} for m in missing],
        "notes": answer["notes"],
    }


def _checker_command(
    checker: str, work: str, images: Sequence[Path], prompt: str, model: str, effort: str
) -> list[str]:
    if checker == "sol":
        command = [
            "codex", "exec", "-m", model, "-c", f'model_reasoning_effort="{effort}"',
            "-s", "read-only", "-C", work, "--skip-git-repo-check", "--ephemeral",
            "--json", "-o", str(Path(work) / "answer.txt"),
        ]  # fmt: skip
        for image in images:
            command += ["-i", str(image)]
        return [*command, "--", prompt]
    if checker == "opus":
        return [
            "claude", "-p", prompt, "--model", model, "--effort", effort,
            "--tools", "Read", "--strict-mcp-config", "--setting-sources", "",
            "--no-session-persistence", "--output-format", "json",
        ]  # fmt: skip
    return [
        "agy", "-p", prompt, "--model", model, "--mode", "plan", "--sandbox",
        "--output-format", "json", "--print-timeout", "1700s",
    ]  # fmt: skip


def run_checker(
    checker: str, image_dir: Path, prompt: str, *, effort: str | None = None
) -> tuple[str, dict[str, Any]]:
    """One model run in a fresh directory holding only the sheet images.

    `sol` gets the images attached and must run no command; `opus` and `neon`
    open the image files with their read tool (Claude Code limited to `Read`;
    Antigravity in plan mode with a sandboxed terminal).
    """
    images = sorted(image_dir.glob("*.png"))
    with tempfile.TemporaryDirectory(prefix="dx-check-") as work:
        for image in images:
            (Path(work) / image.name).write_bytes(image.read_bytes())
        model, default_effort = CHECKERS[checker]
        effort = effort or default_effort
        copies = [Path(work) / i.name for i in images]
        command = _checker_command(checker, work, copies, prompt, model, effort)
        started = datetime.now(UTC).isoformat(timespec="seconds")
        done = subprocess.run(
            command, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            check=False, timeout=3600,
        )  # fmt: skip
        if done.returncode != 0:
            raise HumanSliceError(f"{checker} failed ({done.returncode}): {done.stderr[-2000:]}")
        extra: dict[str, Any] = {}
        if checker == "sol":
            text = (Path(work) / "answer.txt").read_text()
            extra["commands_run"] = _commands_run(done.stdout)
            if extra["commands_run"]:
                raise HumanSliceError(f"sol ran {extra['commands_run']} command(s); refused")
        else:
            out = json.loads(done.stdout)
            if checker == "neon" and out.get("status") != "SUCCESS":
                raise HumanSliceError(f"neon status {out.get('status')}")
            if checker == "opus" and out.get("is_error"):
                raise HumanSliceError(f"opus error: {str(out)[:500]}")
            text = out.get("result" if checker == "opus" else "response", "")
            extra["usage"] = out.get("usage")
            if checker == "opus":
                extra["num_turns"] = out.get("num_turns")
    shown = [
        ("<workdir>" + p[len(work) :]) if p.startswith(work) else p for p in command if p != prompt
    ]
    return text, {"model": model, "effort": effort, "started": started, "argv": shown, **extra}


def disagreements_of_checks(checks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Lines where the checkers do not all say `correct`, and every claimed missing item."""
    names = sorted(checks)
    lines = next(iter(checks.values()))["lines"]
    review = []
    for i, line in enumerate(lines):
        verdicts = {c: checks[c]["answer"]["items"][i] for c in names}
        if any(v["verdict"] != "correct" for v in verdicts.values()):
            review.append({"n": i + 1, "line": line, "verdicts": verdicts})
    missing = [dict(m, checker=c) for c in names for m in checks[c]["answer"]["missing"]]
    return {"lines": review, "missing": missing}


# --- headless label A (owner-approved Plan Brief p1-0f-test, choice 1) -----------

LABEL_A_EFFORT = "high"
CLAUDE_FILE_PREFACE = (
    "The images of the sheet are the PNG files in the current directory: overview.png "
    "and the tile-rR-cC.png tiles. Open each of them with the Read tool; that is how you "
    "see the images. Do not open any other file.\n\n"
)


def run_claude_label(
    image_dir: Path, instructions: str, *, effort: str = LABEL_A_EFFORT
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Label A in a fresh Claude Code process limited to the Read tool."""
    prompt = CLAUDE_FILE_PREFACE + GPT_PROMPT + instructions
    text, run = run_checker("opus", image_dir, prompt, effort=effort)
    run["source"] = "headless claude -p, fresh process per sheet, Read tool only"
    return parse_answer(text), run


# --- review questions and Neon hints (Plan Brief p1-0f-test, choice 2) -----------

HINTS_DIR = DATA_DIR / "hints"
TEXTLAYER_RESOLUTIONS = DATA_DIR / "textlayer-resolutions.jsonl"
HINT_CHECKER = "neon"


def item_line(field: str, value: Any) -> str:
    """One item (or title-block value) as a plain line, as in `check_lines`."""
    if value is None:
        return "nothing"
    if field.startswith("title_block."):
        return f"title block {field.split('.', 1)[1]}: {value}"
    record: dict[str, Any] = {
        "title_block": dict.fromkeys(TITLE_BLOCK_FIELDS),
        **{f: [] for f in LIST_FIELDS},
    }
    record[field] = [value]
    return check_lines(record)[len(TITLE_BLOCK_FIELDS)]


def review_questions(
    result: Mapping[str, Any], textlayer_misses: Sequence[str]
) -> list[dict[str, Any]]:
    """What the owner decides on one sheet: each disagreement, then each text-layer
    miss of an agreed item that is not a recorded quirk."""
    questions: list[dict[str, Any]] = [
        {
            "id": f"d{i}",
            "kind": "disagreement",
            "field": d["field"],
            "a": d["a"],
            "b": d["b"],
            "text": f"label A: {item_line(d['field'], d['a'])} | "
            f"label B: {item_line(d['field'], d['b'])}",
        }
        for i, d in enumerate(result["disagreements"], 1)
    ]
    questions += [
        {"id": f"t{i}", "kind": "textlayer", "text": "both labels agree, but the PDF text "
         f"layer does not confirm it: {miss}"}
        for i, miss in enumerate(textlayer_misses, 1)
    ]  # fmt: skip
    return questions


def hint_prompt(questions: Sequence[Mapping[str, Any]], instructions: str) -> str:
    listed = "\n".join(f"- {q['id']}: {q['text']}" for q in questions)
    return (
        "Two independent labels of one engineering drawing sheet were compared. The "
        "questions below are where they disagree, or where an agreed item could not be "
        "confirmed automatically. A person will decide each one; your reading is a hint "
        "for them.\n\n"
        "The images of the sheet are overview.png (whole sheet, scaled down) and "
        "tile-rR-cC.png (full resolution, overlapping tiles). Use these images only: do not "
        "open any other file, run any command or search anything. Open the tiles: small "
        "symbols and digits are only readable at full resolution.\n\n"
        f"## Questions\n\n{listed}\n\n"
        "## Task\n\n"
        "For each question, say what the sheet actually prints, which label matches the "
        "labelling instructions below (`A`, `B`, `both`, `neither`; for an agreed item "
        "`both` means it is right), and where on the sheet it is (view and position, so a "
        "person can find it quickly). Count carefully when the question is about how many "
        "times something is printed, and list each place.\n\n"
        "Answer with one JSON object and nothing else:\n"
        '{"answers": [{"id": "d1", "reading": "what is printed", "matches": "A", '
        '"where": "front view, upper left"}]}\n'
        "Answer every id exactly once.\n\n"
        f"## Labelling instructions\n\n{instructions}"
    )


def parse_hints(text: str, ids: Sequence[str]) -> list[dict[str, str]]:
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        answer = json.loads(body)
    except json.JSONDecodeError as error:
        raise HumanSliceError(f"hint answer is not JSON: {error}") from error
    answers = answer.get("answers") if isinstance(answer, dict) else None
    if (
        not isinstance(answers, list)
        or sorted(str(a.get("id")) for a in answers if isinstance(a, dict)) != sorted(ids)
        or len(answers) != len(ids)
    ):
        raise HumanSliceError("hint answer must answer every id exactly once")
    out = []
    for a in answers:
        if a.get("matches") not in ("A", "B", "both", "neither"):
            raise HumanSliceError(f"{a.get('id')}: matches must be A, B, both or neither")
        out.append({k: str(a.get(k, "")) for k in ("id", "reading", "matches", "where")})
    return sorted(out, key=lambda a: ids.index(a["id"]))
