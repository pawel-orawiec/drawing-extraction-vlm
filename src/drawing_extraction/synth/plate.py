"""Plate part family: seeded sampling of geometry and annotations, and its record.

Every labelled value is built from integers and `Decimal` and stored as the
canonical decimal string that is also printed. Floats appear only when the
template converts geometry to sheet coordinates.
"""

from __future__ import annotations

import datetime as dt
import random
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from drawing_extraction.normalize import canonical_decimal
from drawing_extraction.schema import Record, empty_record

Tolerance = dict[str, str]


def dec(value: Decimal | int | str) -> str:
    """Canonical decimal string; fails loudly rather than store a non-canonical label."""
    text = format(Decimal(value), "f")
    if canonical_decimal(text) != text:
        raise ValueError(f"non-canonical decimal {text!r}")
    return text


@dataclass(frozen=True)
class Dim:
    kind: str
    nominal: str
    count: int = 1
    tolerance: Tolerance | None = None
    thread: str | None = None
    angle: str | None = None
    boxed: bool = False  # theoretically exact dimension; carries no tolerance

    def item(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "nominal": self.nominal,
            "count": self.count,
            "tolerance": None if self.tolerance is None else dict(self.tolerance),
            "thread_designation": self.thread,
            "angle": self.angle,
        }

    @property
    def value(self) -> Decimal:
        return Decimal(self.nominal)


@dataclass(frozen=True)
class Frame:
    characteristic: str
    tolerance: str
    diameter_zone: bool = False
    material_condition: str | None = None
    datums: tuple[str, ...] = ()

    def item(self) -> dict[str, Any]:
        return {
            "characteristic": self.characteristic,
            "tolerance": self.tolerance,
            "diameter_zone": self.diameter_zone,
            "material_condition": self.material_condition,
            "datums": list(self.datums),
        }


@dataclass(frozen=True)
class Finish:
    parameter: str
    value: str

    @property
    def text(self) -> str:
        return f"{self.parameter} {self.value}"


@dataclass
class Plate:
    width: Dim
    height: Dim
    thickness: Dim
    corner: Dim | None = None  # 4x radius or 4x chamfer
    holes: Dim | None = None  # 4x diameter, rectangular pattern
    hole_margin: Decimal = Decimal(0)
    hole_pitch_x: Dim | None = None
    hole_pitch_y: Dim | None = None
    hole_frame: Frame | None = None
    bore: Dim | None = None  # at the plate centre
    bore_x: Dim | None = None
    bore_y: Dim | None = None
    bore_chamfer: Dim | None = None
    bore_frame: Frame | None = None
    bore_finish: Finish | None = None
    threads: Dim | None = None  # 2x, on the horizontal centre line
    thread_pitch: Dim | None = None
    face_flatness: Frame | None = None  # face A (side view, right edge)
    face_parallelism: Frame | None = None  # opposite face
    face_finish: Finish | None = None
    general_finish: Finish | None = None
    title_block: dict[str, str | None] = field(default_factory=dict)
    bom: list[dict[str, Any]] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)
    redacted: list[str] = field(default_factory=list)  # title-block cells blacked out

    def dimensions(self) -> list[Dim]:
        dims = [
            self.width,
            self.height,
            self.thickness,
            self.corner,
            self.holes,
            self.hole_pitch_x,
            self.hole_pitch_y,
            self.bore,
            self.bore_x,
            self.bore_y,
            self.bore_chamfer,
            self.threads,
            self.thread_pitch,
        ]
        return [d for d in dims if d is not None]

    def frames(self) -> list[Frame]:
        frames = [self.face_flatness, self.face_parallelism, self.bore_frame, self.hole_frame]
        return [f for f in frames if f is not None]

    def datums(self) -> list[str]:
        return sorted({letter for f in self.frames() for letter in f.datums})

    def finishes(self) -> list[Finish]:
        finishes = [self.general_finish, self.face_finish, self.bore_finish]
        return [f for f in finishes if f is not None]


def plate_record(plate: Plate) -> Record:
    record = empty_record()
    record["title_block"].update(plate.title_block)
    record["dimensions"] = [d.item() for d in plate.dimensions()]
    record["gdt"] = [f.item() for f in plate.frames()]
    record["datums"] = plate.datums()
    counts = Counter((f.parameter, f.value) for f in plate.finishes())
    record["surface_finish"] = [
        {"parameter": p, "value": v, "count": n} for (p, v), n in sorted(counts.items())
    ]
    record["bom"] = [dict(row) for row in plate.bom]
    return record


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------

ABSENT_RATES = {
    "material": 0.15,
    "general_tolerance": 0.20,
    "revision": 0.20,
    "gdt": 0.25,
    "surface_finish": 0.15,
    "bom": 0.70,
}


@dataclass(frozen=True)
class Vocabulary:
    """Units, value lists and clearances of one drafting convention.

    Sizes are canonical decimal strings in the drawing's unit. Integer ranges
    (`width`, `height`) count `quantum` steps. Clearances in the sampler are
    written in millimetres and converted with `clear`.
    """

    unit: str
    quantum: Decimal
    width: tuple[int, int, int]  # randrange(low, high, step) in quanta
    height: tuple[int, int, int]  # low, upper cap, step in quanta
    thicknesses: tuple[str, ...]
    symmetric: tuple[str, ...]
    deviations: tuple[tuple[str, str], ...]
    limit_half_widths: tuple[str, ...]
    hole_diameters: tuple[str, ...]
    hole_margins: tuple[str, ...]
    hole_fits: tuple[str, ...]  # empty: the alternative hole tolerance is a limit
    hole_symmetric: str
    position: tuple[str, ...]
    bore_diameters: tuple[str, ...]
    bore_fits: tuple[str, ...]  # empty: no ISO 286 fits (inch)
    bore_deviations: tuple[tuple[str, str], ...]
    bore_chamfers: tuple[str, ...]
    perpendicularity: tuple[str, ...]
    bore_finishes: tuple[str, ...]
    threads: dict[int, str]  # metric size -> coarse pitch; empty: no threads
    corner_radii: tuple[str, ...]
    corner_chamfers: tuple[str, ...]
    flatness: tuple[str, ...]
    flatness_fallback: tuple[str, ...]
    parallelism: tuple[str, ...]
    general_finishes: tuple[tuple[str, str], ...]
    face_finishes: tuple[tuple[str, str], ...]
    titles: tuple[str, ...]
    materials: tuple[str, ...]
    general_tolerances: tuple[str, ...]
    drawing_prefixes: tuple[str, ...]
    revisions: tuple[str, ...]
    sheet: str
    bom_parts: tuple[tuple[str, str, str | None], ...]
    mm_per_unit: Decimal = Decimal(1)

    def clear(self, millimetres: int) -> Decimal:
        if self.mm_per_unit == 1:
            return Decimal(millimetres)
        return Decimal(millimetres) / self.mm_per_unit


ISO_VOCABULARY = Vocabulary(
    unit="mm",
    quantum=Decimal(1),
    width=(60, 205, 5),
    height=(40, 140, 5),
    thicknesses=("5", "6", "8", "10", "12", "15", "16", "20", "25"),
    symmetric=("0.1", "0.05", "0.2", "0.02", "0.3"),
    deviations=(("0.1", "0"), ("0", "-0.1"), ("0.2", "0"), ("0.05", "-0.02"), ("0.1", "0.05")),
    limit_half_widths=("0.1", "0.05", "0.2"),
    hole_diameters=("4.5", "5.5", "6.6", "9", "11", "13.5"),
    hole_margins=("8", "10", "12", "15", "20"),
    hole_fits=("H12", "H13"),
    hole_symmetric="0.1",
    position=("0.1", "0.2", "0.3", "0.05"),
    bore_diameters=tuple(str(d) for d in (8, 10, 12, 16, 20, 22, 25, 30, 32, 35, 40, 50)),
    bore_fits=("H7", "H8", "H6", "F7", "G7", "JS7", "K7"),
    bore_deviations=(
        ("0.021", "0"),
        ("0.025", "0"),
        ("0.018", "0"),
        ("0.03", "0.01"),
        ("0.015", "-0.005"),
    ),
    bore_chamfers=("0.5", "1", "1.5", "2"),
    perpendicularity=("0.01", "0.02", "0.03", "0.05"),
    bore_finishes=("0.8", "1.6", "0.4"),
    threads={4: "0.7", 5: "0.8", 6: "1", 8: "1.25", 10: "1.5", 12: "1.75"},
    corner_radii=("2", "3", "4", "5", "6", "8", "10"),
    corner_chamfers=("1", "2", "3", "4", "5"),
    flatness=("0.01", "0.02", "0.05", "0.1"),
    flatness_fallback=("0.02", "0.05"),
    parallelism=("0.02", "0.05", "0.1"),
    general_finishes=(("Ra", "3.2"), ("Ra", "6.3"), ("Ra", "12.5"), ("Rz", "25")),
    face_finishes=(("Ra", "1.6"), ("Ra", "0.8"), ("Ra", "3.2"), ("Rz", "6.3")),
    titles=(
        "Mounting plate",
        "Base plate",
        "Adapter plate",
        "Cover plate",
        "Motor mounting plate",
        "Bearing support plate",
        "Clamping plate",
        "Sensor bracket plate",
        "Spacer plate",
        "Guide rail end plate",
    ),
    materials=(
        "S235JR",
        "S355J2",
        "C45E",
        "42CrMo4",
        "X5CrNi18-10",
        "EN AW-6082-T6",
        "EN AW-7075-T651",
        "EN-GJL-250",
        "CuZn39Pb3",
        "POM-C",
    ),
    general_tolerances=("ISO 2768-m", "ISO 2768-f", "ISO 2768-mK", "ISO 2768-fH", "ISO 2768-c"),
    drawing_prefixes=("PL", "DX", "MP", "BP", "AP"),
    revisions=("A", "B", "C", "D", "E", "01", "02", "03"),
    sheet="1/1",
    bom_parts=(
        ("ISO 4762 M6x20", "Socket head cap screw", "8.8"),
        ("ISO 4762 M8x25", "Socket head cap screw", "10.9"),
        ("ISO 8734 6x20", "Dowel pin", "1.3505"),
        ("ISO 7089 8", "Plain washer", "St"),
        ("ISO 4032 M10", "Hex nut", "8"),
        ("DIN 472 32x1.2", "Retaining ring", "C75S"),
        ("6204-2RS", "Deep groove ball bearing", None),
    ),
)

# ASME Y14.5 inch practice: three decimals everywhere, no ISO 286 fits, and no
# threads in this slice (spec P1.0b, "Known gaps").
INCH_VOCABULARY = Vocabulary(
    unit="in",
    quantum=Decimal("0.001"),
    width=(2500, 8250, 250),
    height=(1500, 5500, 250),
    thicknesses=("0.250", "0.375", "0.500", "0.625", "0.750", "1.000"),
    symmetric=("0.005", "0.010", "0.002", "0.020"),
    deviations=(
        ("0.005", "0.000"),
        ("0.000", "-0.005"),
        ("0.010", "0.000"),
        ("0.003", "-0.001"),
        ("0.005", "0.002"),
    ),
    limit_half_widths=("0.005", "0.010", "0.002"),
    hole_diameters=("0.201", "0.257", "0.281", "0.332", "0.391", "0.453"),
    hole_margins=("0.375", "0.500", "0.625", "0.750"),
    hole_fits=(),
    hole_symmetric="0.005",
    position=("0.005", "0.010", "0.014", "0.020"),
    bore_diameters=("0.375", "0.500", "0.625", "0.750", "1.000", "1.250", "1.500", "2.000"),
    bore_fits=(),
    bore_deviations=(
        ("0.002", "0.000"),
        ("0.001", "0.000"),
        ("0.003", "0.001"),
        ("0.002", "-0.001"),
    ),
    bore_chamfers=("0.020", "0.030", "0.060"),
    perpendicularity=("0.001", "0.002", "0.005"),
    bore_finishes=("32", "16", "63"),
    threads={},
    corner_radii=("0.062", "0.125", "0.188", "0.250", "0.375"),
    corner_chamfers=("0.030", "0.060", "0.125"),
    flatness=("0.001", "0.002", "0.003", "0.005"),
    flatness_fallback=("0.002", "0.005"),
    parallelism=("0.002", "0.005", "0.010"),
    general_finishes=(("Ra", "125"), ("Ra", "63"), ("Ra", "250")),
    face_finishes=(("Ra", "63"), ("Ra", "32"), ("Ra", "125")),
    titles=(
        "MOUNTING PLATE",
        "BASE PLATE",
        "ADAPTER PLATE",
        "COVER PLATE",
        "MOTOR MOUNT PLATE",
        "BEARING PLATE",
        "CLAMP PLATE",
        "SENSOR BRACKET",
        "SPACER PLATE",
        "END PLATE",
    ),
    materials=(
        "AISI 1018",
        "AISI 4140",
        "AL 6061-T6",
        "AL 7075-T6",
        "SST 303",
        "SST 17-4 PH",
        "ASTM A36",
        "ACETAL",
        "BRASS C360",
    ),
    general_tolerances=(
        "X.XX ±.01 X.XXX ±.005",
        "X.XX ±.02 X.XXX ±.010",
        "X.XX ±.01 X.XXX ±.003",
    ),
    drawing_prefixes=("DWG", "SK", "MFG"),  # no single letters: they read as datums
    revisions=("A", "B", "C", "D", "E", "F"),
    sheet="1 OF 1",
    bom_parts=(
        ("SHCS-1/4-20X0.75", "SOCKET HEAD CAP SCREW", "ALLOY STEEL"),
        ("DP-0.250X1.00", "DOWEL PIN", "SST 416"),
        ("FW-0.25", "FLAT WASHER", "STEEL ZN"),
        ("HN-1/4-20", "HEX NUT", "GRADE 5"),
        ("6204-2RS", "BALL BEARING", None),
        ("RR-1.250", "RETAINING RING", "SPRING STEEL"),
    ),
    mm_per_unit=Decimal("25.4"),
)


def _p(rng: random.Random, probability: float) -> bool:
    return rng.random() < probability


def _linear_tolerance(
    rng: random.Random, nominal: Decimal, p_none: float, v: Vocabulary
) -> Tolerance | None:
    r = rng.random()
    if r < p_none:
        return None
    r = (r - p_none) / (1 - p_none)
    if r < 0.5:
        return {"type": "symmetric", "value": rng.choice(v.symmetric)}
    if r < 0.8:
        upper, lower = rng.choice(v.deviations)
        return {"type": "deviation", "upper": upper, "lower": lower}
    half = Decimal(rng.choice(v.limit_half_widths))
    return {"type": "limits", "max": dec(nominal + half), "min": dec(nominal - half)}


def _bore_limits(rng: random.Random, nominal: Decimal, v: Vocabulary) -> Tolerance:
    upper_value = Decimal(rng.choice(v.bore_deviations)[0])
    q = Decimal("0.001")
    return {
        "type": "limits",
        "max": dec((nominal + upper_value).quantize(q)),
        "min": dec(nominal.quantize(q)),
    }


def _bore_tolerance(rng: random.Random, nominal: Decimal, v: Vocabulary) -> Tolerance | None:
    r = rng.random()
    if not v.bore_fits:  # inch: limits are the usual bore callout
        if r < 0.4:
            return _bore_limits(rng, nominal, v)
        if r < 0.8:
            upper, lower = rng.choice(v.bore_deviations)
            return {"type": "deviation", "upper": upper, "lower": lower}
        if r < 0.95:
            return {"type": "symmetric", "value": rng.choice(v.symmetric)}
        return None
    if r < 0.55:
        return {"type": "fit", "designation": rng.choice(v.bore_fits)}
    if r < 0.85:
        upper, lower = rng.choice(v.bore_deviations)
        return {"type": "deviation", "upper": upper, "lower": lower}
    if r < 0.95:
        return _bore_limits(rng, nominal, v)
    return None


def _date(rng: random.Random) -> str:
    start = dt.date(2023, 1, 1)
    return (start + dt.timedelta(days=rng.randrange(0, 1418))).isoformat()


def sample_plate(rng: random.Random, v: Vocabulary = ISO_VOCABULARY) -> Plate:
    absent = [name for name, rate in ABSENT_RATES.items() if _p(rng, rate)]

    q = v.quantum
    width = Decimal(rng.randrange(*v.width)) * q
    h_low, h_cap, h_step = v.height
    height = Decimal(rng.randrange(h_low, int(min(width / q, Decimal(h_cap))) + h_step, h_step)) * q
    thickness = Decimal(rng.choice(v.thicknesses))
    plate = Plate(
        width=Dim("linear", dec(width), tolerance=_linear_tolerance(rng, width, 0.6, v)),
        height=Dim("linear", dec(height), tolerance=_linear_tolerance(rng, height, 0.6, v)),
        thickness=Dim(
            "linear", dec(thickness), tolerance=_linear_tolerance(rng, thickness, 0.5, v)
        ),
        absent=absent,
    )
    has_gdt = "gdt" not in absent

    # Hole pattern near the corners.
    hole_d = margin = Decimal(0)
    if _p(rng, 0.85):
        hole_d = Decimal(rng.choice(v.hole_diameters))
        margins = [
            Decimal(m)
            for m in v.hole_margins
            if Decimal(m) >= hole_d + v.clear(2) and height - 2 * Decimal(m) >= v.clear(20)
        ]
        if margins:
            margin = rng.choice(margins)
            r = rng.random()
            hole_tol: Tolerance | None = None
            if r < 0.15:
                if v.hole_fits:
                    hole_tol = {"type": "fit", "designation": rng.choice(v.hole_fits)}
                else:
                    half = Decimal(v.hole_symmetric)
                    hole_tol = {"type": "limits", "max": dec(hole_d + half), "min": dec(hole_d)}
            elif r < 0.3:
                hole_tol = {"type": "symmetric", "value": v.hole_symmetric}
            plate.holes = Dim("diameter", dec(hole_d), count=4, tolerance=hole_tol)
            plate.hole_margin = margin
            positioned = has_gdt and _p(rng, 0.75)
            if positioned:
                datums = ("A", "B", "C") if _p(rng, 0.7) else ("A", "B")
                r = rng.random()
                condition = "M" if r < 0.45 else ("L" if r < 0.5 else None)
                plate.hole_frame = Frame(
                    "position", rng.choice(v.position), True, condition, datums
                )
            for attr, span in (("hole_pitch_x", width), ("hole_pitch_y", height)):
                pitch = span - 2 * margin
                tol = None if positioned else _linear_tolerance(rng, pitch, 0.5, v)
                setattr(plate, attr, Dim("linear", dec(pitch), tolerance=tol, boxed=positioned))

    # Central bore, clear of the hole pattern.
    bore_d = Decimal(0)
    if _p(rng, 0.8):
        limit = min(width, height) / 2
        if plate.holes is not None:
            cx, cy = width / 2 - margin, height / 2 - margin
            centre_distance = (cx * cx + cy * cy).sqrt()
            limit = min(limit, 2 * (centre_distance - hole_d / 2 - v.clear(4)))
        choices = [Decimal(d) for d in v.bore_diameters if Decimal(d) <= limit]
        if choices:
            bore_d = rng.choice(choices)
            plate.bore = Dim("diameter", dec(bore_d), tolerance=_bore_tolerance(rng, bore_d, v))
            plate.bore_x = Dim(
                "linear", dec(width / 2), tolerance=_linear_tolerance(rng, width / 2, 0.6, v)
            )
            plate.bore_y = Dim(
                "linear", dec(height / 2), tolerance=_linear_tolerance(rng, height / 2, 0.6, v)
            )
            if _p(rng, 0.4):
                angle = "45" if _p(rng, 0.85) else "30"
                plate.bore_chamfer = Dim("chamfer", rng.choice(v.bore_chamfers), angle=angle)
            if has_gdt and _p(rng, 0.6):
                plate.bore_frame = Frame(
                    "perpendicularity", rng.choice(v.perpendicularity), True, None, ("A",)
                )
            if "surface_finish" not in absent and _p(rng, 0.6):
                plate.bore_finish = Finish("Ra", rng.choice(v.bore_finishes))

    # Two threaded holes on the horizontal centre line.
    if v.threads and _p(rng, 0.5):
        size = rng.choice(sorted(v.threads))
        m = Decimal(size)
        chamfer_r = Decimal(plate.bore_chamfer.nominal) if plate.bore_chamfer else Decimal(0)
        pitches = []
        for t in range(10, int(width), 5):
            half = Decimal(t) / 2
            if bore_d and half - m / 2 < bore_d / 2 + chamfer_r + 4:
                continue
            if half + m / 2 > width / 2 - 6:
                continue
            if plate.holes is not None:
                dx = abs(half - (width / 2 - margin))
                dy = height / 2 - margin
                if (dx * dx + dy * dy).sqrt() < (hole_d + m) / 2 + 4:
                    continue
            pitches.append(Decimal(t))
        if pitches:
            pitch = rng.choice(pitches)
            designation = f"M{size}" if _p(rng, 0.6) else f"M{size}x{v.threads[size]}"
            plate.threads = Dim("thread", dec(m), count=2, thread=designation)
            plate.thread_pitch = Dim(
                "linear", dec(pitch), tolerance=_linear_tolerance(rng, pitch, 0.6, v)
            )

    # Corners.
    r = rng.random()
    corner_limit = min(width, height) / 6
    if plate.holes is not None:
        corner_limit = min(corner_limit, margin - hole_d / 2 - v.clear(1))
    if r < 0.4:
        radii = [Decimal(c) for c in v.corner_radii if Decimal(c) <= corner_limit]
        if radii:
            plate.corner = Dim("radius", dec(rng.choice(radii)), count=4)
    elif r < 0.7:
        sizes = [Decimal(c) for c in v.corner_chamfers if Decimal(c) <= corner_limit]
        if sizes:
            plate.corner = Dim("chamfer", dec(rng.choice(sizes)), count=4, angle="45")

    # Face tolerances.
    if has_gdt:
        if _p(rng, 0.6):
            plate.face_flatness = Frame("flatness", rng.choice(v.flatness))
        if _p(rng, 0.4):
            plate.face_parallelism = Frame("parallelism", rng.choice(v.parallelism), datums=("A",))
        if not plate.frames():
            plate.face_flatness = Frame("flatness", rng.choice(v.flatness_fallback))

    if "surface_finish" not in absent:
        plate.general_finish = Finish(*rng.choice(v.general_finishes))
        if _p(rng, 0.5):
            plate.face_finish = Finish(*rng.choice(v.face_finishes))

    material = None if "material" in absent else rng.choice(v.materials)
    number = f"{rng.choice(v.drawing_prefixes)}-{rng.randrange(1000, 100000)}"
    if _p(rng, 0.3):
        number += f"-{rng.randrange(1, 20):02d}"
    title = rng.choice(v.titles)
    plate.title_block = {
        "drawing_number": number,
        "title": title,
        "revision": None if "revision" in absent else rng.choice(v.revisions),
        "material": material,
        "scale": None,  # set by the template once a drawing scale fits
        "units": v.unit,
        "general_tolerance": None
        if "general_tolerance" in absent
        else rng.choice(v.general_tolerances),
        "sheet": v.sheet,
        "date": _date(rng),
    }

    if "bom" not in absent:
        rows: list[dict[str, Any]] = [
            {
                "item": "1",
                "part_number": number,
                "description": title,
                "quantity": 1,
                "material": material,
            }
        ]
        for k, (part, description, part_material) in enumerate(
            rng.sample(v.bom_parts, rng.randrange(1, 5)), start=2
        ):
            rows.append(
                {
                    "item": str(k),
                    "part_number": None if _p(rng, 0.2) else part,
                    "description": description,
                    "quantity": rng.choice([1, 2, 4, 6, 8]),
                    "material": None if _p(rng, 0.2) else part_material,
                }
            )
        plate.bom = rows
    return plate


def hard_cases(record: Record, absent: list[str]) -> list[str]:
    tolerances = [d["tolerance"] for d in record["dimensions"] if d["tolerance"] is not None]
    cases = {
        "fit": any(t["type"] == "fit" for t in tolerances),
        "stacked_deviation": any(t["type"] == "deviation" for t in tolerances),
        "limits": any(t["type"] == "limits" for t in tolerances),
        "gdt_modifier": any(f["material_condition"] for f in record["gdt"]),
        "three_datum_frame": any(len(f["datums"]) == 3 for f in record["gdt"]),
        "multi_row_bom": len(record["bom"]) >= 2,
        "count_prefix": any(d["count"] > 1 for d in record["dimensions"]),
        # A missing parts list is the common case for a single part; it is not hard.
        "absent_fields": bool(set(absent) - {"bom"}),
    }
    return [name for name, present in cases.items() if present]


def density(record: Record) -> int:
    scalars = sum(v is not None for v in record["title_block"].values())
    lists = sum(
        len(record[name]) for name in ("dimensions", "gdt", "datums", "surface_finish", "bom")
    )
    return scalars + lists


def tier(cases: list[str]) -> str:
    return "easy" if len(cases) <= 1 else ("medium" if len(cases) <= 3 else "hard")
