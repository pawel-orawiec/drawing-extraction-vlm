"""P2.2a gate point 3 summary: ncu kernel DRAM bytes plus the counted H2D bytes.

  scripts/p2_2a_ncu_summary.py RUN_DIR OUT_DIR COMMAND

RUN_DIR holds `{reference,ours}.csv` (ncu --csv) and `{mode}-bytes.json`
(the workload's counted H2D bytes). Writes OUT_DIR/summary.json and copies
the raw exports next to it. GPU-side traffic = H2D bytes written into DRAM
(counted) + the kernels' DRAM reads and writes (measured).
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from drawing_extraction.engine import ncu_report


def main(argv: list[str]) -> int:
    run, out, command = Path(argv[0]), Path(argv[1]), argv[2]
    sides: dict[str, Any] = {}
    for mode in ("reference", "ours"):
        kernels = ncu_report.totals(ncu_report.parse((run / f"{mode}.csv").read_text()))
        counted = json.loads((run / f"{mode}-bytes.json").read_text())
        sides[mode] = {
            "kernels_measured": kernels,
            "h2d_bytes_counted": counted["h2d_bytes"],
            "gpu_side_bytes": kernels["total_bytes"] + counted["h2d_bytes"],
            "sheets": counted["sheets"],
        }

    def run_cmd(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()

    gpus = run_cmd("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    ratio = sides["reference"]["gpu_side_bytes"] / sides["ours"]["gpu_side_bytes"]
    summary = {
        "kind": "p2.2a-ncu",
        "spec": "docs/specs/p2-2-gpu-kernels.md",
        "batch": 8,
        "metrics": list(ncu_report.METRICS),
        "git_commit": run_cmd("git", "rev-parse", "HEAD"),
        "platform": "rtx3090_server"
        if platform.machine() == "x86_64" and "RTX 3090" in gpus
        else "unknown",
        "gpus": gpus.splitlines(),
        "ncu": run_cmd("/usr/local/cuda-13.0/bin/ncu", "--version").splitlines()[-1:],
        "command": command,
        "sides": sides,
        "reference_over_ours": ratio,
        "gate_point_3": sides["ours"]["gpu_side_bytes"] < sides["reference"]["gpu_side_bytes"],
    }
    out.mkdir(parents=True)
    for f in run.iterdir():
        shutil.copy(f, out / f.name)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("reference_over_ours", "gate_point_3")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
