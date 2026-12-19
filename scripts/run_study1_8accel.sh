#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Live 8-Accelerator (3x Blackhole P150A L1 SRAM PRIMARY + 5x AMD Instinct MI50 FP32) Study 1 Runner
# Streams line-buffered telemetry every 2 seconds directly to stdout (ZERO silent headless jobs).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
if [[ -f "$ROOT/.local_env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.local_env"
fi
SHM="/dev/shm/eg_study1_8accel.shm"
SC_BIN="${SC_BIN:-/dev/shm/sc_225113_prepped.bin}"

TT_TOOL="${TT_TOOLCHAIN_ROOT:-/opt/tenstorrent/toolchains}"
TT_METAL_RT="${TT_METAL_RT:-$TT_TOOL/ttnn-0.80.0rc6}"
TT_METAL_SRC="${TT_METAL_SRC:-/opt/tenstorrent/tt-metal}"
HWLOC_LIB="${HWLOC_LIB:-/usr/lib/x86_64-linux-gnu}"

rm -f "$SHM"

cleanup() {
  if [[ -n "${P150_PID:-}" ]] && kill -0 "$P150_PID" 2>/dev/null; then
    kill -TERM "$P150_PID" 2>/dev/null || true
    wait "$P150_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Start coordinator (creates SHM + initializes 5x MI50, waits for 3x P150A primary ready!)
HIP_VISIBLE_DEVICES=1,2,3,0,4 OMP_NUM_THREADS=16 \
  "$ROOT/bin/eg_study1_single_cell" \
    --sc-bin "$SC_BIN" \
    --shm-file "$SHM" \
    --out "$ROOT/edition_a_public/study1_single_cell_225113_audit.json" \
    --centroids "$ROOT/edition_a_public/study1_centroids.json" &
COORD_PID=$!

# Wait until SHM header is initialized
for _ in $(seq 1 120); do
  [[ -s "$SHM" ]] && break
  sleep 0.25
done

# Launch 3x Blackhole P150A L1 SRAM PRIMARY worker (0 B GDDR6 weights, 0 CPU neural ops!)
LD_LIBRARY_PATH="$TT_TOOL/llvm-20/lib:$TT_TOOL/llvm-deps/usr/lib/x86_64-linux-gnu:$TT_METAL_RT/build/lib:$TT_TOOL/ttnn.libs:$HWLOC_LIB:${LD_LIBRARY_PATH:-}" \
TT_METAL_RUNTIME_ROOT="$TT_METAL_RT" \
TT_METAL_HOME="$TT_METAL_SRC" \
TT_MESH_GRAPH_DESC_PATH="$ROOT/config/p150_x3_mesh_graph_descriptor.textproto" \
OMP_NUM_THREADS=10 \
  "$ROOT/bin/p150_embeddinggemma_l1" \
    --mode bf16 \
    --sc-bin "$SC_BIN" \
    --shm-file "$SHM" 2>&1 | grep --line-buffered -E '^\[P150A-EG\]|FATAL|TT_THROW|TT_FATAL' &
P150_PID=$!

wait "$COORD_PID"
RC=$?
wait "$P150_PID" || true
exit "$RC"
