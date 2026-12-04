# Notice: human-drafted slice `p1.0-human-v1`

The 80 sheets of this slice (20 `dev`, 60 `test`) are pages of a third-party
dataset that is licensed under the Creative Commons Attribution 4.0
International licence (CC BY 4.0).

## Source

- **Title:** Open Mechanical 3D Models Dataset: 100 Components in STEP/IGES Format
- **Creator:** Munguia, Javier (University of Warwick), as stated in the record
- **Record:** Zenodo, DOI [10.5281/zenodo.24167336](https://doi.org/10.5281/zenodo.24167336),
  version V1.0, published 2026-11-12
- **File used:** `1- 100 2D orthographic drawings.pdf` (100 pages, 35,513,665
  bytes, SHA-256 `aede14d63e4831b547f4e2180e231c766beec3796051d14100d83e648edc02d6`)
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
  dataset README asks for attribution by citing the DOI above.

The record describes the drawings as undergraduate students' work and notes
that some drawings may contain errors that have not been corrected. Names and
dates on the sheets were anonymised by black boxes in the source.

## Changes made

- The PDF is split into single pages; 80 of the 100 pages are used (screening
  and split rules: `docs/specs/p1-0f-human-slice.md`, lock
  `benchmarks/frozen/p1.0-human-v1.lock.json`).
- Each used page is rasterised to a PNG at 200 DPI with pypdfium2.
- The drawings themselves are not modified. The PDF is not redistributed in
  this repository; `drawing-human-slice fetch` downloads it from the record
  and checks its hash.
- The labels (`records/`, `unscored/`, `labels/`, `adjudication.jsonl`) are
  this project's own work, made with two independent models, a text-layer check,
  owner adjudication and an owner sample check. They are not part of the source
  dataset. The source creator does not endorse them.

## How to cite

Munguia, J. (2026). *Open Mechanical 3D Models Dataset: 100 Components in
STEP/IGES Format* (Version V1.0) [Data set]. Zenodo.
https://doi.org/10.5281/zenodo.24167336
