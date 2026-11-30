"""Human-drafted slice (spec P1.0f): screening, split, owner check sample, source check, pages."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from reportlab.pdfgen import canvas

from drawing_extraction import human


def screening_lines(excluded: dict[int, int] | None = None, pages: int = 100) -> list[str]:
    excluded = excluded or {}
    rows = []
    for page in range(1, pages + 1):
        if page in excluded:
            rows.append({"page": page, "status": "excluded", "rule": excluded[page], "reason": "x"})
        else:
            rows.append({"page": page, "status": "eligible"})
    return [json.dumps(r) for r in rows]


def test_screening_accepts_complete_table() -> None:
    rows = human.parse_screening(screening_lines({3: 1, 7: 4}))
    assert [r.page for r in rows if r.status == "excluded"] == [3, 7]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows[:-1],  # missing page
        lambda rows: [rows[1], rows[0], *rows[2:]],  # out of order
        lambda rows: [
            json.dumps({"page": 1, "status": "excluded", "rule": 9, "reason": "x"}),
            *rows[1:],
        ],
        lambda rows: [
            json.dumps({"page": 1, "status": "excluded", "rule": 1, "reason": " "}),
            *rows[1:],
        ],
        lambda rows: [json.dumps({"page": 1, "status": "eligible", "rule": 2}), *rows[1:]],
        lambda rows: [json.dumps({"page": 1, "status": "maybe"}), *rows[1:]],
        lambda rows: [json.dumps({"page": 1, "status": "eligible", "note": "x"}), *rows[1:]],
    ],
)
def test_screening_rejects_bad_tables(mutate) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(human.HumanSliceError):
        human.parse_screening(mutate(screening_lines()))


def test_split_is_fixed_sized_and_disjoint() -> None:
    eligible = [p for p in range(1, 101) if p not in {5, 50, 95}]
    a = human.assign(eligible)
    assert a == human.assign(list(reversed(eligible)))  # input order does not matter
    assert (len(a["dev"]), len(a["test"]), len(a["reserve"])) == (20, 60, 17)
    assert sorted(a["dev"] + a["test"] + a["reserve"]) == sorted(eligible)
    assert a["dev"] + a["test"] + a["reserve"] == human.shuffled(eligible)


def test_drop_is_replaced_by_next_reserve_page() -> None:
    eligible = list(range(1, 101))
    base = human.assign(eligible)
    dropped = base["test"][3]
    after = human.assign(eligible, [human.Drop(dropped, "unreadable")])
    assert dropped not in after["test"]
    assert after["test"][-1] == base["reserve"][0]
    assert after["reserve"] == base["reserve"][1:]
    assert after["dev"] == base["dev"]


def test_drop_outside_dev_test_is_refused() -> None:
    eligible = list(range(1, 101))
    reserve_page = human.assign(eligible)["reserve"][0]
    with pytest.raises(human.HumanSliceError):
        human.assign(eligible, [human.Drop(reserve_page, "x")])


def test_too_few_test_sheets_stops() -> None:
    eligible = list(range(1, 80))  # 79 eligible: 20 dev + 59 test, no reserve
    test = human.assign(eligible)["test"]
    drops = [human.Drop(p, "x") for p in test[:10]]
    with pytest.raises(human.HumanSliceError, match="stop and ask"):
        human.assign(eligible, drops)


def test_drops_need_a_reason() -> None:
    with pytest.raises(human.HumanSliceError):
        human.parse_drops([json.dumps({"page": 4, "reason": ""})])


def test_owner_check_sample_is_seeded_balanced_and_disjoint() -> None:
    sheets = {p: p % 6 != 0 for p in range(1, 81)}  # 13 raster-only pages
    sample = human.owner_check_sample(sheets)
    first, ext = sample["first"], sample["extension"]
    assert sum(not sheets[p] for p in first) == 5 and sum(sheets[p] for p in first) == 5
    assert sum(not sheets[p] for p in ext) == 5 and sum(sheets[p] for p in ext) == 5
    assert not set(first) & set(ext)
    assert sample == human.owner_check_sample(dict(reversed(list(sheets.items()))))
    few = {p: p > 3 for p in range(1, 81)}  # only 3 raster-only pages
    assert sum(not few[p] for p in human.owner_check_sample(few)["first"]) == 3


def test_source_check_and_fetch_refuse_wrong_bytes(tmp_path: Path) -> None:
    with pytest.raises(human.HumanSliceError):
        human.check_source(b"%PDF-1.5 not the file")
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.5 not the file")
    dest = tmp_path / "out" / "source.pdf"
    with pytest.raises(human.HumanSliceError):
        human.fetch(dest, url=bad.as_uri())
    assert not dest.exists() and not dest.with_suffix(".part").exists()


def _two_page_pdf() -> bytes:
    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=(200, 100))
    c.drawString(10, 50, "DIMENSIONS ARE IN MILLIMETRES 12.5")
    c.showPage()
    c.rect(10, 10, 50, 50)  # vector graphics only: no text layer
    c.showPage()
    c.save()
    return out.getvalue()


def test_pages_render_deterministically_and_detect_text_layer() -> None:
    doc = pdfium.PdfDocument(_two_page_pdf())
    try:
        assert human.has_text_layer(doc, 1) and not human.has_text_layer(doc, 2)
        png = human.render_page(doc, 1)
        assert png == human.render_page(doc, 1)
        image = pdfium.PdfDocument(human.page_pdf(doc, 2))
        assert len(image) == 1
        image.close()
    finally:
        doc.close()


def test_manifest_row_marks_human_level0_held_out() -> None:
    row = human.manifest_row(human.Sheet(human.sheet_id(7), "test", 7, False))
    assert row == {
        "sheet_id": "human-zenodo24167336-p007",
        "split": "test",
        "source": "human",
        "template_group": "held_out",
        "template": "zenodo24167336",
        "degradation_level": 0,
        "text_layer": False,
    }
