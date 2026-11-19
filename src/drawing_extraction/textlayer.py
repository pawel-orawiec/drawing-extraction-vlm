"""Text-layer check: every labelled string must be printed on the sheet.

Spec: docs/specs/p1-0-synthetic-generator.md, "Text-layer check". This module
deliberately does not import the generator. Expected strings are derived from
the ground-truth record alone, using drafting conventions (ISO 129 prefixes,
ISO 1101 symbols), and searched in text that pypdfium2 extracts from the PDF.

Each expected string is a regular-expression *needle*. Needles with the same
pattern are counted together: the pattern must occur at least as many times as
the record requires it (two `Ra 0.8` symbols, datum `A` on its symbol and in
every frame that references it).
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw

from drawing_extraction.iso_symbols import (
    DIAMETER_VARIANTS,
    GDT_SYMBOL,
    MATERIAL_CONDITION_SYMBOL,
    PLUS_MINUS,
)

Record = Mapping[str, Any]

_DIA = "[" + "".join(DIAMETER_VARIANTS) + "]"
_TIMES = "[xX\u00d7]"
_MINUS = "[-\u2212]"
# A number must not continue another number, nor carry a sign, prefix letter,
# diameter or plus-minus sign that would make it a different printed item.
_NUM_BEFORE = "(?<![0-9.,+\\-\u2212A-Za-z\u00b1" + "".join(DIAMETER_VARIANTS) + "])"
_NUM_AFTER = r"(?![0-9.,°])"
# Absence of a count prefix: "4x ⌀6" must not satisfy a count-1 "⌀6".
_NO_COUNT = "".join(f"(?<![0-9]{sign} )(?<![0-9]{sign})" for sign in ("x", "X", "\u00d7"))
_WORD_BEFORE = r"(?<![A-Za-z0-9])"
_WORD_AFTER = r"(?![A-Za-z0-9])"
# `units` is an enum: an inch sheet states it in a note ("DIMENSIONS ARE IN INCHES").
_UNIT_WORDS = {
    "mm": _WORD_BEFORE + "mm" + _WORD_AFTER,
    "in": _WORD_BEFORE + "(?:in|inch|inches|INCH|INCHES)" + _WORD_AFTER,
}


@dataclass(frozen=True)
class Needle:
    pattern: str
    label: str


@dataclass
class TextLayerReport:
    missing: list[str] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    inconsistent: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.forbidden or self.inconsistent)

    def errors(self) -> list[str]:
        return (
            [f"missing: {m}" for m in self.missing]
            + [f"forbidden: {f}" for f in self.forbidden]
            + [f"inconsistent label: {i}" for i in self.inconsistent]
        )


# --------------------------------------------------------------------------
# Needle construction
# --------------------------------------------------------------------------


def _number(value: str) -> str:
    """Regex body for a canonical decimal: decimal comma, U+2212 and a missing
    leading zero (inch style `.250`) accepted."""
    sign, body = (_MINUS, value[1:]) if value.startswith("-") else ("", value)
    zero = ""
    if body.startswith("0."):
        zero, body = "0?", body[1:]
    return sign + zero + re.escape(body).replace(r"\.", "[.,]")


def _bare_number(value: str) -> str:
    return _NUM_BEFORE + _number(value) + _NUM_AFTER


def _signed_number(value: str) -> str:
    """A deviation as printed: '+' optional for positive values; zero may carry
    either sign (ASME `-.000`)."""
    if set(value) <= {"0", "."}:
        return _NUM_BEFORE + r"[+\-\u2212]?" + _number(value) + _NUM_AFTER
    if value.startswith("-"):
        return r"(?<![0-9.,])" + _number(value) + _NUM_AFTER
    return _NUM_BEFORE + r"\+?" + _number(value) + _NUM_AFTER


def _text(value: str) -> str:
    body = r"\s+".join(re.escape(part) for part in value.split())
    before = _WORD_BEFORE if value[:1].isalnum() else ""
    after = _WORD_AFTER if value[-1:].isalnum() else ""
    return before + body + after


def _count_prefix(count: int) -> str:
    if count == 1:
        return _NO_COUNT
    return rf"(?<![0-9]){count}\s*{_TIMES}\s*"


def _dimension_needles(i: int, dim: Mapping[str, Any]) -> list[Needle]:
    base = f"/dimensions/{i}"
    kind, nominal, count = dim["kind"], dim["nominal"], dim["count"]
    tol = dim["tolerance"]
    prefix = _count_prefix(count)
    needles: list[Needle] = []

    def main(value: str) -> str:
        if kind == "diameter":
            return prefix + _DIA + r"\s*" + _number(value) + _NUM_AFTER
        if kind == "radius":
            return prefix + r"(?<![A-Za-z])R\s*" + _number(value) + _NUM_AFTER
        if kind == "angular":
            return prefix + _NUM_BEFORE + _number(value) + r"\s*°"
        return prefix + _NUM_BEFORE + _number(value) + _NUM_AFTER

    if kind == "thread":
        designation = re.escape(dim["thread_designation"]).replace("x", _TIMES)
        needles.append(
            Needle(
                prefix + _WORD_BEFORE + designation + rf"(?![0-9.,A-Za-z]|\s*{_TIMES}\s*[0-9])",
                f"{base} thread {dim['thread_designation']!r}",
            )
        )
    elif kind == "chamfer":
        pattern = (
            prefix
            + _NUM_BEFORE
            + _number(nominal)
            + rf"\s*{_TIMES}\s*"
            + _number(dim["angle"])
            + r"\s*°"
        )
        needles.append(Needle(pattern, f"{base} chamfer {nominal}x{dim['angle']}°"))
    elif tol is not None and tol["type"] == "limits":
        # The basic size is not printed for limit dimensions; check the limits.
        needles.append(Needle(main(tol["max"]), f"{base} limit max {tol['max']}"))
        needles.append(Needle(_bare_number(tol["min"]), f"{base} limit min {tol['min']}"))
    elif tol is not None and tol["type"] == "symmetric":
        # Matched with its dimension, so a `±` elsewhere (a general-tolerance
        # block) cannot stand in for it.
        value = tol["value"]
        pattern = main(nominal) + r"\s*" + PLUS_MINUS + r"\s*" + _number(value) + _NUM_AFTER
        needles.append(Needle(pattern, f"{base} {kind} {nominal} ±{value} (count {count})"))
    elif tol is not None and tol["type"] == "fit":
        designation = tol["designation"]
        pattern = main(nominal) + r"\s*" + re.escape(designation) + r"(?![A-Za-z0-9/])"
        needles.append(Needle(pattern, f"{base} {kind} {nominal} {designation} (count {count})"))
    else:
        needles.append(Needle(main(nominal), f"{base} {kind} {nominal} (count {count})"))

    if tol is not None and tol["type"] == "deviation":
        for key in ("upper", "lower"):
            needles.append(Needle(_signed_number(tol[key]), f"{base} deviation {key} {tol[key]}"))
    return needles


def _datum_needle(letter: str, label: str) -> Needle:
    return Needle(_WORD_BEFORE + re.escape(letter) + _WORD_AFTER, label)


def expected_needles(record: Record) -> list[Needle]:
    """Every printed string the record claims, as needles (with repetition)."""
    needles: list[Needle] = []
    for name, value in record["title_block"].items():
        if value is not None:
            pattern = _UNIT_WORDS[value] if name == "units" else _text(value)
            needles.append(Needle(pattern, f"/title_block/{name} {value!r}"))

    for i, dim in enumerate(record["dimensions"]):
        needles.extend(_dimension_needles(i, dim))

    for i, frame in enumerate(record["gdt"]):
        base = f"/gdt/{i}"
        symbol = GDT_SYMBOL[frame["characteristic"]]
        needles.append(Needle(re.escape(symbol), f"{base} symbol {frame['characteristic']}"))
        tol = frame["tolerance"]
        if frame["diameter_zone"]:
            pattern = _DIA + r"\s*" + _number(tol) + _NUM_AFTER
        else:
            pattern = _bare_number(tol)
        needles.append(Needle(pattern, f"{base} tolerance {tol}"))
        if frame["material_condition"] is not None:
            glyph = MATERIAL_CONDITION_SYMBOL[frame["material_condition"]]
            needles.append(Needle(re.escape(glyph), f"{base} modifier {glyph}"))
        for letter in frame["datums"]:
            needles.append(_datum_needle(letter, f"{base} datum reference {letter}"))

    for letter in record["datums"]:
        needles.append(_datum_needle(letter, f"/datums {letter}"))

    for i, finish in enumerate(record["surface_finish"]):
        pattern = (
            r"(?<![A-Za-z])"
            + re.escape(finish["parameter"])
            + r"\s*"
            + _number(finish["value"])
            + _NUM_AFTER
        )
        label = f"/surface_finish/{i} {finish['parameter']} {finish['value']}"
        needles.extend(Needle(pattern, label) for _ in range(finish["count"]))

    for i, row in enumerate(record["bom"]):
        base = f"/bom/{i}"
        for key in ("item", "part_number", "description", "material"):
            if row[key] is not None:
                needles.append(Needle(_text(row[key]), f"{base}/{key} {row[key]!r}"))
        needles.append(Needle(_bare_number(str(row["quantity"])), f"{base}/quantity"))
    return needles


def forbidden_needles(record: Record) -> list[Needle]:
    """Strings that must not be printed because the record says the field is absent."""
    needles: list[Needle] = []
    if not record["gdt"]:
        symbols = {*GDT_SYMBOL.values(), "⊥"}  # ⊥ is a common ⟂ substitute
        for symbol in sorted(symbols):
            needles.append(Needle(re.escape(symbol), f"GD&T symbol {symbol} but gdt is empty"))
    if not record["surface_finish"]:
        needles.append(
            Needle(r"(?<![A-Za-z])R[az]\s*[0-9]", "surface requirement but surface_finish is empty")
        )
    if record["title_block"]["general_tolerance"] is None:
        needles.append(Needle(r"ISO\s*2768", "ISO 2768 printed but general_tolerance is null"))
        needles.append(
            Needle(r"X\.XX", "inch general-tolerance block printed but general_tolerance is null")
        )
    return needles


def label_inconsistencies(record: Record) -> list[str]:
    """Record-internal facts the drawing conventions imply."""
    problems = []
    for i, dim in enumerate(record["dimensions"]):
        tol = dim["tolerance"]
        # The basic size of a limit dimension is not printed; it must lie within
        # the printed limits (P1.0 decision 6).
        if tol is not None and tol["type"] == "limits":
            low, nominal, high = (Decimal(v) for v in (tol["min"], dim["nominal"], tol["max"]))
            if not low <= nominal <= high:
                problems.append(
                    f"/dimensions/{i}: nominal {dim['nominal']} outside limits "
                    f"{tol['min']}..{tol['max']}"
                )
        designation = dim["thread_designation"]
        metric = dim["kind"] == "thread" and designation and designation.startswith("M")
        if metric and not re.fullmatch(rf"M{re.escape(dim['nominal'])}(x.*)?", designation):
            problems.append(
                f"/dimensions/{i}: nominal {dim['nominal']} does not match {designation!r}"
            )
    return problems


# --------------------------------------------------------------------------
# Checking
# --------------------------------------------------------------------------


def check_text(record: Record, text: str) -> TextLayerReport:
    report = TextLayerReport(inconsistent=label_inconsistencies(record))
    required: Counter[str] = Counter()
    labels: dict[str, list[str]] = {}
    for needle in expected_needles(record):
        required[needle.pattern] += 1
        labels.setdefault(needle.pattern, []).append(needle.label)
    for pattern, n_required in required.items():
        found = len(re.findall(pattern, text))
        if found < n_required:
            unique = sorted(set(labels[pattern]))
            report.missing.append(f"{'; '.join(unique)} — found {found}, need {n_required}")
    for needle in forbidden_needles(record):
        if re.search(needle.pattern, text):
            report.forbidden.append(needle.label)
    return report


@dataclass(frozen=True)
class TextObject:
    """One PDF text object: its text, baseline origin and ink right edge (points)."""

    text: str
    x: float
    y: float
    right: float
    em: float  # font size in page space
    upright: bool


def _text_objects(pdf: bytes, page_index: int = 0) -> list[TextObject]:
    document = pdfium.PdfDocument(pdf)
    try:
        page = document[page_index]
        textpage = page.get_textpage()
        objects = []
        for obj in page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_TEXT]):
            n_bytes = pdfium_raw.FPDFTextObj_GetText(obj.raw, textpage.raw, None, 0)
            buffer = (ctypes.c_ushort * max(1, n_bytes // 2))()
            pdfium_raw.FPDFTextObj_GetText(obj.raw, textpage.raw, buffer, n_bytes)
            matrix = obj.get_matrix()
            right = obj.get_bounds()[2]
            objects.append(
                TextObject(
                    text=bytes(buffer).decode("utf-16-le").rstrip("\x00"),
                    x=matrix.e,
                    y=matrix.f,
                    right=right,
                    em=obj.get_font_size() * abs(matrix.a),
                    upright=matrix.b == 0 and matrix.c == 0 and matrix.a > 0,
                )
            )
        return objects
    finally:
        document.close()


def text_objects(pdf: bytes, page_index: int = 0) -> list[str]:
    """Text of each PDF text object on a page, exactly as stored, in file order."""
    return [obj.text for obj in _text_objects(pdf, page_index)]


# A text object continues the previous one when it starts on the same baseline
# within this many ems of the previous ink: a font switch inside one printed
# string ("4X " + "⌀" + ".257") splits it into objects. Separate strings on a
# sheet (table cells, frame cells) are at least 0.5 em apart.
JOIN_GAP_EM = 0.4


def text_runs(pdf: bytes, page_index: int = 0) -> list[str]:
    """Text objects in file order, with continuations of one printed string joined."""
    runs: list[str] = []
    previous: TextObject | None = None
    for obj in _text_objects(pdf, page_index):
        joined = (
            previous is not None
            and obj.upright
            and previous.upright
            and abs(obj.y - previous.y) < 0.01 * previous.em
            and -0.05 * previous.em <= obj.x - previous.right <= JOIN_GAP_EM * previous.em
        )
        if joined:
            runs[-1] += obj.text
        else:
            runs.append(obj.text)
        previous = obj
    return runs


def extract_text(pdf: bytes, method: str = "objects") -> str:
    """`objects` (primary), `page` (pdfium reading order) or `pdftotext` (poppler)."""
    if method == "objects":
        return "\n".join(text_runs(pdf))
    if method == "page":
        document = pdfium.PdfDocument(pdf)
        try:
            return str(document[0].get_textpage().get_text_range())
        finally:
            document.close()
    if method == "pdftotext":
        binary = shutil.which("pdftotext")
        if binary is None:
            raise FileNotFoundError("pdftotext is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sheet.pdf"
            path.write_bytes(pdf)
            proc = subprocess.run(
                [binary, "-layout", "-enc", "UTF-8", str(path), "-"],
                capture_output=True,
                check=True,
            )
        return proc.stdout.decode("utf-8")
    raise ValueError(f"unknown extraction method {method!r}")


def check_pdf(record: Record, pdf: bytes, method: str = "objects") -> TextLayerReport:
    return check_text(record, extract_text(pdf, method))
