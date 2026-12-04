#!/usr/bin/env bash
# Side instance for testing a Qwen4-35B-A3B pack NEXT TO production (port 11236, loopback only).
# Mirrors production's flags (MTP solo depth 2, interleave 50:64, 6 active) with its own HOME, so
# logs/usage never mix with production's ~/.mlx-serve; SSD prefix cache off; small hot cache.
# Usage: serve-test.sh <pack dir> [extra mlx-serve args]   (env: PORT CTX RESERVE PREFIX_MEM TEST_HOME)
set -euo pipefail
MODEL="${1:?usage: serve-test.sh <pack dir> [args]}"; shift
BIN="$HOME/.local/opt/mlx-serve-yarn/zig-out/bin/mlx-serve"
TEST_HOME="${TEST_HOME:-$HOME/.local/share/qwen35-test}"
mkdir -p "$TEST_HOME/.mlx-serve/logs"
export HOME="$TEST_HOME"
export MLX_SERVE_WIRED=fit
export MLX_SERVE_INTERLEAVE=50:64
export MLX_SERVE_AGENT_TOOLS_OFF=Agent,Workflow,ListAgents
export MLX_SERVE_WEB_SEARCH_URL=http://127.0.0.1:8888
ulimit -n 65536 2>/dev/null || ulimit -n 10240
exec "$BIN" --model "$MODEL" --serve --host 127.0.0.1 --port "${PORT:-11236}" \
  --max-concurrent 6 --max-active 6 --mtp-solo --mtp-depth 2 \
  --ctx-size "${CTX:-1048576}" --os-reserve-gib "${RESERVE:-32}" \
  --prefix-cache-mem "${PREFIX_MEM:-8GB}" --prefix-cache-entries 16 --prefix-cache-disk off \
  --tokenize-cache-entries 8 --metrics --timeout 3600 "$@"
