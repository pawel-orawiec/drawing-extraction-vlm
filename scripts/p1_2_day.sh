#!/usr/bin/env bash
# Brief p1-2-day queue: wait for the 500-drawing run, then the merged-adapter check, then
# the 2000-drawing run. Artifacts are committed by the agent between steps.
set -euo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "p1_2_datasize.sh 500" >/dev/null; do sleep 60; done
scripts/p1_2_merged.sh
scripts/p1_2_datasize.sh 2000
echo "== $(date -Is) day finished"
