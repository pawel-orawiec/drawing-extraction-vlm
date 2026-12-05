#!/usr/bin/env bash
# P2.2b served run (spec P2.2 part B; brief p2-2b-kernel): the frozen E2 configuration
# (vLLM W4A16, merged 2B) with the vision-attention plugin, then the P1.3 benchmark and score.
# Usage: scripts/p2_2_serve_run.sh MODE C OUT_DIR [extra drawing-serve-bench args]
#   MODE = fa (plugin loaded, FlashAttention inherited) or int8 (our kernel).
# vLLM and its environment are unchanged: the plugin comes in through PYTHONPATH and
# VLLM_PLUGINS for this server only. Writes OUT_DIR as drawing-serve-bench does, plus
# metrics.json and the plugin settings in server.json.
set -euo pipefail
mode="$1"; c="$2"; out="$3"; shift 3
ckpt=build/p1.3/ckpt/qwen3.5-2b-r1-merged-w4a16
bench="${DX_BENCH:-build/benchmarks/p1.0-dev}"
split="${DX_SPLIT:-dev}"  # test: also pass --split test --allow-test --timed N
plugin=/data/drawing-extraction-vlm/p2.2/plugin
[ -e "$out" ] && { echo "$out exists"; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 >= 1024')" ] || { echo "GPU busy"; exit 1; }
export UV_NO_SYNC=1
export PYTHONPATH="$PWD/src:$plugin" VLLM_PLUGINS=dx_int8_vitattn DX_VIT_ATTN="$mode"
srv="build/p2.2/servers/$(basename "$out")-$(date +%s)"
mkdir -p "$(dirname "$srv")" "$(dirname "$out")"
scripts/p1_3_serve.sh "$ckpt" "$c" "$srv"
pid=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['pid'])" "$srv/server.json")
rc=0
uv run drawing-serve-bench --engine vllm --checkpoint "$ckpt" --benchmark "$bench" \
  --concurrency "$c" --server-info "$srv/server.json" --output "$out" "$@" || rc=$?
kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
for _ in $(seq 120); do
  [ -z "$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 >= 1024')" ] && break; sleep 1
done
[ -d "$out" ] || { echo "bench failed (rc $rc)"; tail -30 "$srv/server.log"; exit 1; }
cp "$srv/server.log" "$out/"
python3 - "$srv/server.json" "$out/server.json" "$mode" "$plugin" <<'PY'
import json, subprocess, sys
s = json.load(open(sys.argv[1]))
s["env"].update({"PYTHONPATH": "src:" + sys.argv[4], "VLLM_PLUGINS": "dx_int8_vitattn",
                 "DX_VIT_ATTN": sys.argv[3]})
s["plugin"] = {"package": "plugins/vllm-int8-vitattn", "installed_to": sys.argv[4],
               "module": "drawing_extraction.kernels.vllm_plugin",
               "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                            text=True).stdout.strip()}
json.dump(s, open(sys.argv[2], "w"), indent=1)
PY
grep -q "DX vision attention: mode=$mode" "$out/server.log" || { echo "plugin not active in server.log"; exit 1; }
[ "$rc" = 0 ] || exit "$rc"
uv run drawing-eval --benchmark "$bench" --predictions "$out/predictions" --split "$split" --per-sheet "$out/per_sheet.jsonl" \
  --output "$out/metrics.json" > /dev/null
grep "DX vision attention" "$out/server.log" | head -3
