"""P2.2b: compare a run's first timed answers with a reference run, sheet by sheet (byte-equal).

Usage: python scripts/p2_2_answers.py RUN_DIR REFERENCE_RUN_DIR
Writes RUN_DIR/answers-vs-reference.json and prints it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def compare(run: Path, ref: Path) -> dict[str, object]:
    same, differ, missing = [], [], []
    for f in sorted((run / "raw").glob("*.txt")):
        other = ref / "raw" / f.name
        if not other.exists():
            missing.append(f.stem)
        elif f.read_bytes() == other.read_bytes():
            same.append(f.stem)
        else:
            differ.append(f.stem)
    return {
        "run": str(run),
        "reference": str(ref),
        "answers_equal": len(same),
        "answers_differ": len(differ),
        "missing_in_reference": missing,
        "differing_sheets": differ,
    }


def main(argv: list[str]) -> int:
    run, ref = Path(argv[0]), Path(argv[1])
    out = run / "answers-vs-reference.json"
    if out.exists():
        print(f"error: {out} exists")
        return 2
    result = compare(run, ref)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "differing_sheets"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
