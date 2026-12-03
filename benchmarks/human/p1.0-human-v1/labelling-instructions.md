# Labelling instructions — human slice `p1.0-human-v1`

These instructions are given word for word to both labellers (label A and
label B, spec P1.0f "Labelling method"). They restate the schema
`drawing-extraction/v1` and the labelling rules; the spec is authoritative
if the two ever differ.

## Your task

You label one sheet of a real 2D mechanical engineering drawing (a student
drawing, mostly ISO, millimetres). Your label becomes ground truth for a
benchmark, so **record exactly what is printed, never guess**. When you are
not sure what a value says, give your best reading and say so in `notes`.

You get only images of the sheet:

- `overview.png`: the whole sheet, scaled down;
- `tile-rR-cC.png`: the sheet at full resolution (200 DPI), cut into
  overlapping tiles, row `R` and column `C` from the top left. Items in an
  overlap appear in two tiles; count them once.

Use the images only. Do not open, search or read any file, and do not run
any command.

## Answer

Answer with one JSON object and nothing else (no Markdown fence):

```
{
  "record": { ...a drawing-extraction/v1 record, layout below... },
  "unscored": [ "short description of each printed item the schema cannot express exactly" ],
  "notes": "uncertain readings, with where they are on the sheet; empty string if none"
}
```

## Record layout

Every key is always present. Absent information is `null` (single values) or
`[]` (lists). Numbers are JSON strings, written as printed.

```
{
  "schema_version": "drawing-extraction/v1",
  "title_block": {
    "drawing_number": string|null, "title": string|null, "revision": string|null,
    "material": string|null, "scale": string|null, "units": "mm"|"in"|null,
    "general_tolerance": string|null, "sheet": string|null,
    "date": "YYYY-MM-DD"|null
  },
  "dimensions": [ {
      "kind": "linear"|"diameter"|"radius"|"angular"|"chamfer"|"thread",
      "nominal": string,
      "count": integer >= 1,
      "tolerance": null
        | {"type": "symmetric", "value": string}
        | {"type": "deviation", "upper": string, "lower": string}
        | {"type": "limits", "max": string, "min": string}
        | {"type": "fit", "designation": string},
      "thread_designation": string|null,
      "angle": string|null
  } ],
  "gdt": [ {
      "characteristic": "straightness"|"flatness"|"circularity"|"cylindricity"|
        "profile_of_a_line"|"profile_of_a_surface"|"parallelism"|"perpendicularity"|
        "angularity"|"position"|"concentricity"|"coaxiality"|"symmetry"|
        "circular_runout"|"total_runout",
      "tolerance": string,
      "diameter_zone": boolean,
      "material_condition": "M"|"L"|null,
      "datums": [ up to 3 letters, in frame order ]
  } ],
  "datums": [ every datum feature letter shown on the sheet, e.g. "A" ],
  "surface_finish": [ {"parameter": "Ra"|"Rz", "value": string, "count": integer >= 1} ],
  "bom": [ {"item": string, "part_number": string|null, "description": string|null,
            "quantity": integer >= 1, "material": string|null} ]
}
```

## Rules

### Numbers

- Decimals with a point, as printed, keeping trailing zeros (`0.020` stays
  `"0.020"`, `12.50` stays `"12.50"`). A leading point gets a zero (`.250` →
  `"0.250"`). No leading `+`; a minus is the ASCII `-`.
- `nominal` is the number only, without `Ø`, `R`, `M` or any other prefix:
  `Ø20` → `"20"`, `R2.5` → `"2.5"`.

### Dimensions

- One item per printed dimension. Identical dimensions printed separately
  (for example in two views) are separate items.
- `count` is the multiplier printed with the value (`4x Ø6`, `4X R2` → `4`);
  otherwise `1`. A word such as `TYP` does not change the count.
- `kind`: `diameter` for `Ø`, `radius` for `R`, `angular` for an angle in
  degrees (`nominal` = the degrees, e.g. `"30"`), `chamfer` for `1x45°`
  (`nominal` `"1"`, `angle` `"45"`), `thread` for a thread callout
  (`nominal` = major diameter, `thread_designation` as printed with `x`,
  e.g. `"M16x1.5"`; a tolerance class printed after it stays in the
  designation, `"M8x1.00 6H"`, and is never a fit), otherwise `linear`. `thread_designation` and `angle` are
  `null` for every other kind.
- Tolerances:
  - `±0.1` → `{"type": "symmetric", "value": "0.1"}`;
  - `+0.021/0` or `+0.021` over `0` → `{"type": "deviation", "upper": "0.021", "lower": "0"}`;
  - `6.012` over `6.000` → `{"type": "limits", "max": "6.012", "min": "6.000"}`, and
    `nominal` is the basic size (`"6"`);
  - `Ø20 h6`, `Ø20 H7/g6` → `{"type": "fit", "designation": "h6"}` (case matters);
  - a dimension covered only by the general tolerance has `"tolerance": null`.
- A dimension in parentheses, or with a footnote marker such as `(r2)` or
  `17.00 (s)*`, is still a dimension: label only its numeric value, with no
  tolerance.
- View labels (`A-A (3:1)`), view scales, section and detail letters,
  balloon numbers and title-block text are not dimensions.

### Title block

- Copy each field as printed. A field hidden by a black box, or a template
  placeholder the drafter never filled in (for example `< >` or
  `<Next assembly>`), is `null`.
- `material` comes from the title block or a general note, as printed
  (`Material: Grey Cast Iron (grade 60)` → `"Grey Cast Iron (grade 60)"`).
- `units`: `"mm"` from a note such as "DIMENSIONS ARE IN MILLIMETRES",
  `"in"` for inches; `null` if the sheet does not say.
- `scale` is the scale printed in the title block only, as printed (`"1:2"`).
- `general_tolerance`: a standard reference as printed (`"ISO 2768-mK"`). A
  general-tolerance table is copied verbatim: its value cells in reading
  order (left to right, then top to bottom), headers such as "TOLERANCES
  ARE", "DECIMALS" or "ANGLES" left out, symbols as printed (`+/-` stays
  `+/-`, `±` stays `±`), whitespace collapsed to single spaces. Example: a
  table whose first row holds `X. +/- 0.5` under DECIMALS and `X. +/- 0.5`
  under ANGLES, then `.X +/- 0.25`, then `.XX +/- 0.125`, gives
  `"X. +/- 0.5 X. +/- 0.5 .X +/- 0.25 .XX +/- 0.125"`. If a standard
  reference and a table both appear, give both in reading order, separated
  by a single space.
- `date` as `YYYY-MM-DD`; `null` if none or if it cannot be read
  unambiguously.
- `sheet` as printed (`"1/1"`, `"1 OF 1"`).

### GD&T, datums, surface finish, parts list

- One `gdt` item per feature control frame. `diameter_zone` is `true` when
  the frame shows `Ø` before the tolerance; `material_condition` is `"M"` or
  `"L"` for the circled symbol, else `null`; datums in frame order.
- `datums` lists each datum feature symbol (the boxed letter on a
  triangle) once.
- `surface_finish`: one item per distinct requirement (`Ra 0.8`); `count` is
  the number of symbols that carry it. A value printed **without** `Ra` or
  `Rz` (for example a title-block cell "SURFACE FINISH 3.2") is **not**
  labelled: put it in `unscored`.
- `bom`: one row per parts-list row, fields as printed, `null` where empty.
- Other tables of values (hole tables, pattern tables, revision tables) are
  not labelled as dimensions: describe each table in `unscored` in one
  line.

### Anything else

- Drafting errors (duplicated or inconsistent dimensions) are labelled as
  printed. You are recording the drawing, not checking the design.
- A value inside a note that only repeats or locates something, such as
  a pitch circle in a hole note (`8X M5 CLEARANCE EQ SPACED ON Ø112.00
  PCD`) or a radius in a general note (`All large fillets are R5.00`), is
  note text: describe the note in `unscored` and do not label the value.
- Anything printed that the schema cannot express exactly (hole callouts
  with depth or counterbore symbols, notes, surface values without a
  parameter, …) goes in `unscored` as a short description. Label the parts
  the schema can express (for example the `Ø` of a counterbored hole) and
  mention the rest in `unscored`.
