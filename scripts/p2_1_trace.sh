#!/usr/bin/env bash
# P2.1 traced runs (spec docs/specs/p2-1-nsys-audit.md, Method 1-2; brief p2-1-audit).
# Usage: scripts/p2_1_trace.sh probe|a|b|c
#   probe: E2 vLLM W4A16 2B, 10 requests at C = 1 (scripts/p2_1_probe.py), build/ only
#   probe-c: E0 PyTorch BF16, 3 requests at C = 1, build/ only
#   a: E2 at C = 1;  b: E2 at C = 32;  c: E0 PyTorch BF16 at C = 1
# a-c run drawing-serve-bench with rule-1 counts; the trace window starts after
# TRACE_AFTER timed requests (default 10 at C = 1, 64 at C = 32) and covers
# TRACE_REQUESTS (default 40 at C = 1, 30 for E0, 96 at C = 32). Everything runs under one
# `nsys launch` session, so client, API server and engine core are in one trace.
set -euo pipefail
cfg="$1"
export UV_NO_SYNC=1 VLLM_USE_FLASHINFER_SAMPLER=0
bf16=build/p1.3/ckpt/qwen3.5-2b-r1-merged
w4=build/p1.3/ckpt/qwen3.5-2b-r1-merged-w4a16
traces=build/p2.1/traces   # -> /data
mkdir -p "$traces"
log=build/p2.1/trace-$cfg.log
case "$cfg" in
  probe|a) engine=vllm; c=1;  ckpt=$w4;   fns=scripts/p2_1_functions.json ;;
  probe-c) engine=torch; c=1; ckpt=$bf16; fns=scripts/p2_1_functions_torch.json ;;
  b)       engine=vllm; c=32; ckpt=$w4;   fns=scripts/p2_1_functions.json ;;
  c)       engine=torch; c=1; ckpt=$bf16; fns=scripts/p2_1_functions_torch.json ;;
  *) echo "unknown config $cfg"; exit 2 ;;
esac
after=${TRACE_AFTER:-$([ "$c" = 32 ] && echo 64 || echo 10)}
count=${TRACE_REQUESTS:-$([ "$c" = 32 ] && echo 96 || { [ "$engine" = torch ] && echo 30 || echo 40; })}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
session="p21-$cfg-$stamp"
prefix="$traces/$cfg-$stamp"
out=artifacts/p2.1/$cfg/run
case "$cfg" in probe*) out=build/p2.1/$cfg-$stamp ;; esac
[ -e "$out" ] && { echo "$out exists"; exit 2; }
avail=$(df --output=avail -B1G /data | tail -1)
[ "$avail" -ge 60 ] || { echo "only ${avail} GB free on /data"; exit 2; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 2; }

inner=$(mktemp)
cat > "$inner" <<INNER
set -euo pipefail
srv=build/p2.1/servers/$cfg-$stamp
if [ "$engine" = vllm ]; then
  scripts/p1_3_serve.sh "$ckpt" "$c" "\$srv"
fi
rc=0
if [ "$cfg" = probe ]; then
  PYTHONPATH=src uv run python scripts/p2_1_probe.py "$session" "$prefix" 10 || rc=\$?
elif [ "$cfg" = probe-c ]; then
  PYTHONPATH=src uv run python scripts/p2_1_probe.py "$session" "$prefix" 3 "$ckpt" || rc=\$?
elif [ "$engine" = vllm ]; then
  uv run drawing-serve-bench --engine vllm --checkpoint "$ckpt" --benchmark build/benchmarks/p1.0-dev \
    --concurrency "$c" --server-info "\$srv/server.json" --output "$out" \
    --trace-after "$after" --trace-requests "$count" \
    --trace-start "nsys start --session=$session -o $prefix --export=sqlite --sample=none --cpuctxsw=none" \
    --trace-stop "nsys stop --session=$session" || rc=\$?
else
  uv run drawing-serve-bench --engine torch --checkpoint "$ckpt" --benchmark build/benchmarks/p1.0-dev \
    --concurrency "$c" --output "$out" \
    --trace-after "$after" --trace-requests "$count" \
    --trace-start "nsys start --session=$session -o $prefix --export=sqlite --sample=none --cpuctxsw=none" \
    --trace-stop "nsys stop --session=$session" || rc=\$?
fi
if [ "$engine" = vllm ]; then
  [ -d "$out" ] && cp "\$srv/server.json" "\$srv/server.log" "$out/" 2>/dev/null || true
  pid=\$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['pid'])" "\$srv/server.json")
  kill -- "-\$pid" 2>/dev/null || kill "\$pid" 2>/dev/null || true
  for _ in \$(seq 120); do [ -z "\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 1; done
fi
exit \$rc
INNER
mkdir -p build/p2.1/servers
echo "$(date -u +%FT%TZ) begin $cfg session $session prefix $prefix" | tee -a "$log"
rc=0
nsys launch --session-new="$session" --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
  --trace-fork-before-exec=true --python-functions-trace="$fns" \
  bash "$inner" >> "$log" 2>&1 || rc=$?
rm -f "$inner"
nsys sessions list >> "$log" 2>&1 || true
ls -la "$prefix".* >> "$log" 2>&1 || true
echo "$(date -u +%FT%TZ) end $cfg rc $rc" | tee -a "$log"
exit $rc
