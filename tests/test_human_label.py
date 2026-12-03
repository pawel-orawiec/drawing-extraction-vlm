"""Two-labeller workflow for the human slice (spec P1.0f, "Labelling method")."""

from __future__ import annotations

import copy
import io
import itertools
import json
from typing import Any

import pytest
from PIL import Image
from reportlab.pdfgen import canvas

from drawing_extraction import human_label as hl
from drawing_extraction.human import HumanSliceError
from drawing_extraction.schema import empty_record


def _dim(nominal: str, kind: str = "linear", count: int = 1) -> dict[str, Any]:
    return {
        "kind": kind,
        "nominal": nominal,
        "count": count,
        "tolerance": None,
        "thread_designation": None,
        "angle": None,
    }


def _record() -> dict[str, Any]:
    record: dict[str, Any] = dict(empty_record())
    record["title_block"] = dict(record["title_block"], title="Brake Disc", units="mm")
    record["dimensions"] = [_dim("3.31"), _dim("3.31"), _dim("180.00", "diameter")]
    record["datums"] = ["A"]
    return record


def test_identical_labels_agree_completely() -> None:
    result = hl.compare(_record(), _record())
    assert result["disagreements"] == []
    assert result["agreed"] == _record()


def test_compare_uses_canonical_keys_and_multisets() -> None:
    a, b = _record(), _record()
    b["dimensions"] = [_dim("180.00", "diameter"), _dim("3.31")]  # order differs, one 3.31 missing
    b["title_block"]["title"] = "Brake  Disc"  # whitespace only: same after normalization
    b["title_block"]["units"] = None
    result = hl.compare(a, b)
    assert result["disagreements"] == [
        {"field": "title_block.units", "a": "mm", "b": None},
        {"field": "dimensions", "a": _dim("3.31"), "b": None},
    ]
    assert result["agreed"]["title_block"]["units"] is None
    assert [d["nominal"] for d in result["agreed"]["dimensions"]] == ["3.31", "180.00"]


def test_trailing_zeros_are_part_of_the_value() -> None:
    a, b = _record(), _record()
    b["dimensions"][2] = _dim("180.0", "diameter")  # as printed: 180.00 is not 180.0
    assert len(hl.compare(a, b)["disagreements"]) == 2


def test_value_difference_is_two_one_sided_items() -> None:
    a, b = _record(), _record()
    b["dimensions"][2] = _dim("18.00", "diameter")
    sides = [(d["a"] is None, d["b"] is None) for d in hl.compare(a, b)["disagreements"]]
    assert sorted(sides) == [(False, True), (True, False)]


def test_invalid_item_in_label_b_is_a_disagreement_never_agreed() -> None:
    a, b = _record(), _record()
    thread = _dim("8", "thread")
    a["dimensions"].append(dict(thread, thread_designation="M8x1.00 6H"))
    b["dimensions"].append(
        dict(thread, thread_designation="M8x1.00", tolerance={"type": "fit", "designation": "6H"})
    )
    assert hl.record_problems(b) and not hl.record_problems(a)
    result = hl.compare(a, b)
    assert [d["field"] for d in result["disagreements"]] == ["dimensions", "dimensions"]
    assert hl.record_problems(result["agreed"]) == []


def test_parse_answer_accepts_fence_and_rejects_bad_shapes() -> None:
    body = {"record": _record(), "unscored": ["SURFACE FINISH 3.2"], "notes": ""}
    assert hl.parse_answer("```json\n" + json.dumps(body) + "\n```")["unscored"] == [
        "SURFACE FINISH 3.2"
    ]
    for bad in ("not json", json.dumps({"record": {}}), json.dumps({**body, "notes": None})):
        with pytest.raises(HumanSliceError):
            hl.parse_answer(bad)


def test_label_file_records_schema_problems() -> None:
    answer: dict[str, Any] = {"record": _record(), "unscored": [], "notes": ""}
    meta: dict[str, Any] = {"model": "m", "images": {}, "instructions_sha256": "x", "run": {}}
    assert hl.label_file("s", "claude", answer, **meta)["problems"] == []
    broken = copy.deepcopy(answer)
    broken["record"]["dimensions"][0]["nominal"] = "3,31"  # valid spelling, not canonical
    assert hl.label_file("s", "gpt", broken, **meta)["problems"]
    with pytest.raises(HumanSliceError):
        hl.label_file("s", "gemini", answer, **meta)


def test_command_events_are_counted() -> None:
    events = "\n".join(
        json.dumps(e)
        for e in (
            {"type": "thread.started"},
            {"type": "item.started", "item": {"type": "reasoning"}},
            {"type": "item.started", "item": {"type": "command_execution", "command": "cat x"}},
            {"type": "item.completed", "item": {"type": "agent_message"}},
        )
    )
    assert hl._commands_run(events + "\nnot json") == 1


def test_sheet_images_are_deterministic_and_cover_the_sheet() -> None:
    image = Image.new("L", (3308, 2339), 255)
    out = io.BytesIO()
    image.save(out, format="PNG")
    first = hl.sheet_images(out.getvalue())
    assert first == hl.sheet_images(out.getvalue())
    assert sorted(first) == ["overview.png"] + [
        f"tile-r{r}-c{c}.png" for r in (1, 2) for c in (1, 2, 3)
    ]
    for length in (2339, 3308, 1000):
        cuts = hl._cuts(length)
        assert cuts[0][0] == 0 and cuts[-1][1] == length
        assert all(nxt[0] < cur[1] for cur, nxt in itertools.pairwise(cuts))


def _sheet_pdf() -> bytes:
    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=(600, 400))
    for x, text in ((10, "DIMENSIONS ARE IN MILLIMETRES"), (300, "3.31")):
        c.drawString(x, 300, text)
    c.drawString(10, 250, "3.31")
    c.drawString(10, 200, "Ø180.00")
    c.drawString(10, 150, "Brake Disc")
    c.drawString(10, 120, "A")
    for x, text in (
        (10, "X."),
        (60, "+/-"),
        (100, "0.5"),
        (300, ".X"),
        (340, "+/-"),
        (380, "0.25"),
    ):
        c.drawString(x, 90, text)
    c.showPage()
    c.save()
    return out.getvalue()


def test_textlayer_check_adapts_units_and_tolerance_table() -> None:
    record = _record()
    record["title_block"]["general_tolerance"] = "X. +/- 0.5 .X +/- 0.25"
    assert hl.textlayer_problems(record, _sheet_pdf()) == []
    wrong = copy.deepcopy(record)
    wrong["title_block"]["general_tolerance"] = "X. +/- 0.5 .X +/- 0.20"
    wrong["dimensions"][2] = _dim("180.50", "diameter")
    problems = hl.textlayer_problems(wrong, _sheet_pdf())
    assert len(problems) == 2
    assert any("0.20" in p for p in problems) and any("180.50" in p for p in problems)


def test_final_record_applies_every_decision_and_refuses_open_ones() -> None:
    a, b = _record(), _record()
    b["dimensions"].append(_dim("5.00", "radius"))
    b["title_block"]["units"] = None
    result = dict(hl.compare(a, b), sheet_id="s")
    by_field = {d["field"]: d for d in result["disagreements"]}
    decisions: list[dict[str, Any]] = [
        dict(by_field["dimensions"], sheet_id="s", value=None),
        dict(by_field["title_block.units"], sheet_id="s", value="mm"),
    ]
    record = hl.final_record(result, decisions)
    assert record == _record()
    with pytest.raises(HumanSliceError, match="not adjudicated"):
        hl.final_record(result, decisions[:1])
    extra = dict(decisions[0], field="gdt")
    with pytest.raises(HumanSliceError, match="match no disagreement"):
        hl.final_record(result, [*decisions, extra])
    added = dict(decisions[0], value=_dim("5.00", "radius"))
    assert len(hl.final_record(result, [added, decisions[1]])["dimensions"]) == 4


def test_check_lines_and_parse_check() -> None:
    record = _record()
    record["dimensions"].append(dict(_dim("8", "thread"), thread_designation="M8x1.00 6H", count=4))
    record["dimensions"][0] = dict(
        _dim("3.31"), tolerance={"type": "deviation", "upper": "0.1", "lower": "-0.05"}
    )
    lines = hl.check_lines(record)
    assert lines[0] == "title block drawing_number: not on sheet"
    assert "dimension (linear): 3.31 +0.1/-0.05" in lines
    assert "dimension (thread): 4x M8x1.00 6H" in lines
    assert "dimension (diameter): Ø180.00" in lines and "datum feature symbol: A" in lines
    n = len(lines)
    items: list[dict[str, Any]] = [
        {"n": i, "verdict": "correct", "note": ""} for i in range(n, 0, -1)
    ]
    good: dict[str, Any] = {
        "items": items,
        "missing": [{"item": "R2", "where": "top view"}],
        "notes": "",
    }
    parsed = hl.parse_check("```json\n" + json.dumps(good) + "\n```", n)
    assert [i["n"] for i in parsed["items"]] == list(range(1, n + 1))
    for bad in (
        dict(good, items=items[1:]),
        dict(good, items=[*items, {"n": 1, "verdict": "correct", "note": ""}]),
        dict(good, items=[dict(items[0], verdict="ok"), *items[1:]]),
        dict(good, items={}),
    ):
        with pytest.raises(HumanSliceError):
            hl.parse_check(json.dumps(bad), n)


def test_check_disagreements_list_every_non_correct_line_and_missing_claim() -> None:
    lines = ["a", "b", "c"]

    def answer(verdicts: list[str], missing: list[dict[str, str]]) -> dict[str, Any]:
        items = [{"n": i, "verdict": v, "note": ""} for i, v in enumerate(verdicts, 1)]
        return {"lines": lines, "answer": {"items": items, "missing": missing, "notes": ""}}

    checks = {
        "opus": answer(["correct", "correct", "correct"], []),
        "sol": answer(["correct", "wrong", "correct"], []),
        "neon": answer(["correct", "correct", "unsure"], [{"item": "R2", "where": "x"}]),
    }
    review = hl.disagreements_of_checks(checks)
    assert [r["n"] for r in review["lines"]] == [2, 3]
    assert review["missing"] == [{"item": "R2", "where": "x", "checker": "neon"}]


def test_checker_commands_keep_models_sandboxed(tmp_path: Any) -> None:
    images = [tmp_path / "overview.png"]
    sol = hl._checker_command("sol", str(tmp_path), images, "P", "gpt-6.2-sol", "medium")
    assert sol[sol.index("-s") + 1] == "read-only" and sol[-2:] == ["--", "P"]
    opus = hl._checker_command("opus", str(tmp_path), images, "P", "claude-opus-5-5", "high")
    assert opus[opus.index("--tools") + 1] == "Read"
    assert opus[opus.index("--effort") + 1] == "high"
    neon = hl._checker_command("neon", str(tmp_path), images, "P", "gemini-4-neon-medium", "x")
    assert neon[neon.index("--mode") + 1] == "plan" and "--sandbox" in neon


def test_review_questions_and_hints() -> None:
    a, b = _record(), _record()
    b["dimensions"].append(_dim("5.00", "radius"))
    b["title_block"]["units"] = None
    result = hl.compare(a, b)
    questions = hl.review_questions(result, ["missing: /title_block/title 'X'"])
    assert [q["id"] for q in questions] == ["d1", "d2", "t1"]
    assert questions[0]["text"] == "label A: title block units: mm | label B: nothing"
    assert questions[1]["text"] == "label A: nothing | label B: dimension (radius): R5.00"
    ids = [q["id"] for q in questions]
    answers = [{"id": i, "reading": "r", "matches": "A", "where": "w"} for i in reversed(ids)]
    hints = hl.parse_hints(json.dumps({"answers": answers}), ids)
    assert [h["id"] for h in hints] == ids
    with pytest.raises(HumanSliceError):
        hl.parse_hints(json.dumps({"answers": answers[:2]}), ids)
    with pytest.raises(HumanSliceError):
        hl.parse_hints(json.dumps({"answers": [dict(x, matches="C") for x in answers]}), ids)
