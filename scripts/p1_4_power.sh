#!/usr/bin/env bash
# P1.4 unit economics: GPU board power of the served student on `dev` (spec P1.4).
# Replays the frozen E2 configuration (vLLM W4A16, merged 2B; P1.3) or E2 with the
# INT8 vision-attention plugin (P2.2b) at C = 32 on the 200 `dev` sheets, sampling
# `nvidia-smi` board power every 200 ms: 30 s idle with the server loaded, then the
# whole benchmark. Writes OUT/power.csv, OUT/window.json and the usual serve-bench
# output with metrics.json, so throughput and accuracy can be checked against P1.3/P2.2.
# Usage: scripts/p1_4_power.sh e2|e2-int8 OUT_DIR
set -euo pipefail
cd "$(dirname "$0")/.."
mode="$1"; out="$2"; c=32
ckpt=build/p1.3/ckpt/qwen3.5-2b-r1-merged-w4a16
bench=build/benchmarks/p1.0-dev
plugin=/data/drawing-extraction-vlm/p2.2/plugin
[ -e "$out" ] && { echo "$out exists"; exit 1; }
busy() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 >= 1024'; }
curl -s localhost:11434/api/generate -d '{"model":"qwen3.8:27b","keep_alive":0}' > /dev/null || true
sleep 3
[ -z "$(busy)" ] || { echo "GPU busy"; exit 1; }
export UV_NO_SYNC=1
case $mode in
  e2) ;;
  e2-int8) export PYTHONPATH="$PWD/src:$plugin" VLLM_PLUGINS=dx_int8_vitattn DX_VIT_ATTN=int8 ;;
  *) echo "mode e2 or e2-int8"; exit 1 ;;
esac
srv="build/p1.4/servers/$mode-$(date +%s)"
mkdir -p "$srv" "$(dirname "$out")" "$out.tmp"
scripts/p1_3_serve.sh "$ckpt" "$c" "$srv"
pid=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['pid'])" "$srv/server.json")
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,clocks.sm,temperature.gpu \
  --format=csv,noheader,nounits -lms 200 > "$out.tmp/power.csv" &
smi=$!
t_idle=$(date +%s.%N); sleep 30
t0=$(date +%s.%N); rc=0
uv run drawing-serve-bench --engine vllm --checkpoint "$ckpt" --benchmark "$bench" \
  --concurrency "$c" --server-info "$srv/server.json" --output "$out" || rc=$?
t1=$(date +%s.%N)
kill "$smi" || true
kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
for _ in $(seq 120); do [ -z "$(busy)" ] && break; sleep 1; done
[ "$rc" = 0 ] && [ -d "$out" ] || { echo "bench failed (rc $rc)"; tail -30 "$srv/server.log"; exit 1; }
mv "$out.tmp/power.csv" "$out/" && rmdir "$out.tmp"
cp "$srv/server.log" "$out/"
[ "$mode" = e2-int8 ] && { grep -q "DX vision attention: mode=int8" "$out/server.log" || { echo "plugin not active"; exit 1; }; }
python3 - "$out/window.json" "$mode" "$t_idle" "$t0" "$t1" <<'PY'
import json, platform, subprocess, sys
q = "--query-gpu=name,driver_version,power.limit,power.default_limit"
gpu = subprocess.run(["nvidia-smi", q, "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
json.dump({"mode": sys.argv[2], "idle_start_unix": float(sys.argv[3]), "bench_start_unix": float(sys.argv[4]),
           "bench_end_unix": float(sys.argv[5]), "concurrency": 32, "sample_ms": 200,
           "gpu": gpu, "platform": "rtx3090_server", "host": platform.node() and "rtx3090 workstation",
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "git_dirty": bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                             capture_output=True, text=True).stdout.strip())},
          open(sys.argv[1], "w"), indent=1)
PY
uv run drawing-eval --benchmark "$bench" --predictions "$out/predictions" --split dev \
  --per-sheet "$out/per_sheet.jsonl" --output "$out/metrics.json" > /dev/null
echo "done $mode"
