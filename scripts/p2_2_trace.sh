#!/usr/bin/env bash
# P2.2b phase 3 (spec P2.2 part B; brief p2-2b-kernel): Nsight Systems trace of E2 at C = 1
# with the plugin, set up exactly like P2.1 trace A (scripts/p2_1_trace.sh a): rule-1 run,
# trace window after 10 timed requests covering 40, same function list and nsys options.
# Usage: scripts/p2_2_trace.sh MODE   (MODE = int8 or fa)
set -euo pipefail
mode="$1"
export UV_NO_SYNC=1 VLLM_USE_FLASHINFER_SAMPLER=0
plugin=/data/drawing-extraction-vlm/p2.2/plugin
export PYTHONPATH="$PWD/src:$plugin" VLLM_PLUGINS=dx_int8_vitattn DX_VIT_ATTN="$mode"
w4=build/p1.3/ckpt/qwen3.5-2b-r1-merged-w4a16
traces=/data/drawing-extraction-vlm/p2.2/traces
stamp=$(date -u +%Y%m%dT%H%M%SZ)
session="p22-$mode-$stamp"
prefix="$traces/$mode-c1-$stamp"
out=artifacts/p2.2/kernel/trace-$mode-c1/run
log=build/p2.2/trace-$mode.log
[ -e "$out" ] && { echo "$out exists"; exit 2; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 2; }
mkdir -p "$(dirname "$out")" build/p2.2/servers
inner=$(mktemp)
cat > "$inner" <<INNER
set -euo pipefail
srv=build/p2.2/servers/trace-$mode-$stamp
scripts/p1_3_serve.sh "$w4" 1 "\$srv"
rc=0
uv run drawing-serve-bench --engine vllm --checkpoint "$w4" --benchmark build/benchmarks/p1.0-dev \
  --concurrency 1 --server-info "\$srv/server.json" --output "$out" \
  --trace-after 10 --trace-requests 40 \
  --trace-start "nsys start --session=$session -o $prefix --export=sqlite --sample=none --cpuctxsw=none" \
  --trace-stop "nsys stop --session=$session" || rc=\$?
[ -d "$out" ] && cp "\$srv/server.json" "\$srv/server.log" "$out/" 2>/dev/null || true
pid=\$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['pid'])" "\$srv/server.json")
kill -- "-\$pid" 2>/dev/null || kill "\$pid" 2>/dev/null || true
for _ in \$(seq 120); do [ -z "\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 1; done
exit \$rc
INNER
echo "$(date -u +%FT%TZ) begin $mode session $session prefix $prefix" | tee -a "$log"
rc=0
nsys launch --session-new="$session" --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
  --trace-fork-before-exec=true --python-functions-trace=scripts/p2_1_functions.json \
  bash "$inner" >> "$log" 2>&1 || rc=$?
rm -f "$inner"
ls -la "$prefix".* >> "$log" 2>&1 || true
grep -q "DX vision attention: mode=$mode" "$out/server.log" || { echo "plugin not active"; rc=1; }
echo "$(date -u +%FT%TZ) end $mode rc $rc trace $prefix" | tee -a "$log"
exit $rc
