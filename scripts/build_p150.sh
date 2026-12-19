#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
if [[ -f "$ROOT/.local_env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.local_env"
fi
TT_TOOL="${TT_TOOLCHAIN_ROOT:-/opt/tenstorrent/toolchains}"
TT_METAL_RT="${TT_METAL_RT:-$TT_TOOL/ttnn-0.80.0rc6}"
TT_METAL_SRC="${TT_METAL_SRC:-/opt/tenstorrent/tt-metal}"
TT_DEPS="${TT_DEPS:-/opt/tenstorrent/deps}"
LLVM_BIN="${LLVM_BIN:-$TT_TOOL/llvm-20/bin}"
LLVM_LIB="${LLVM_LIB:-$TT_TOOL/llvm-20/lib}"
LLVM_DEPS_LIB="${LLVM_DEPS_LIB:-$TT_TOOL/llvm-deps/usr/lib/x86_64-linux-gnu}"
HWLOC_LIB="${HWLOC_LIB:-/usr/lib/x86_64-linux-gnu}"

export LD_LIBRARY_PATH="$LLVM_LIB:$LLVM_DEPS_LIB:$TT_METAL_RT/build/lib:$TT_TOOL/ttnn.libs:$HWLOC_LIB:${LD_LIBRARY_PATH:-}"
mkdir -p "$ROOT/bin" "$ROOT/build/p150"

CXXFLAGS=(
  -std=c++20 -O3 -Wall -Wextra -Werror -Wno-unused-parameter
  -ffile-prefix-map="$ROOT=." -fmacro-prefix-map="$ROOT=."
  -ffile-prefix-map="$TT_METAL_SRC=tt-metal" -fmacro-prefix-map="$TT_METAL_SRC=tt-metal"
  -ffile-prefix-map="$TT_DEPS=tt-deps" -fmacro-prefix-map="$TT_DEPS=tt-deps"
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11
  -isystem /usr/include/c++/11 -isystem /usr/include/x86_64-linux-gnu/c++/11
  -mavx2 -mf16c -mfma -fopenmp=libgomp -fPIE -DNTEST -DFMT_HEADER_ONLY -DSPDLOG_FMT_EXTERNAL
  -I"$ROOT/src"
  -isystem "$TT_METAL_SRC"
  -isystem "$TT_METAL_SRC/ttnn/api"
  -isystem "$TT_METAL_SRC/ttnn/cpp"
  -isystem "$TT_METAL_SRC/tt_metal/api"
  -isystem "$TT_METAL_SRC/tt_metal"
  -isystem "$TT_METAL_SRC/tt_metal/hostdevcommon/api"
  -isystem "$TT_METAL_SRC/tt_stl"
  -isystem "$TT_METAL_SRC/tt_metal/third_party/umd/device/api"
  -isystem "$TT_METAL_SRC/tt_metal/third_party/tracy/public"
  -isystem "$TT_DEPS/fmt-11.1.4/include"
  -isystem "$TT_DEPS/reflect-1.2.6"
  -isystem "$TT_DEPS/enchantum-8ca5b0eb7e7ebe0252e5bc6915083f1dd1b8294e/enchantum/include"
  -isystem "$TT_DEPS/json-3.11.3/include"
  -isystem "$TT_DEPS/tt-logger-1.1.8/include"
  -isystem "$TT_DEPS/spdlog-1.15.2/include"
)

LDFLAGS=(
  -pie
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11
  -L"$TT_METAL_RT/build/lib"
  -L"$TT_TOOL/ttnn.libs"
  -L"$HWLOC_LIB"
  -l:_ttnncpp.so -ltt_metal -ltt_stl -l:libhwloc.so.15 -lz -lgomp -pthread -lrt
  -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1
)

echo "[P150-EG-BUILD] Compiling tt_blackhole_l1_sram_encoder with clang++-20 + TT-Metalium 0.80.0rc6..."
"$LLVM_BIN/clang++" "${CXXFLAGS[@]}" \
  "$ROOT/src/tt_blackhole_l1_sram_encoder.cpp" \
  "$ROOT/src/eg_tokenizer.cpp" \
  "$ROOT/src/sc_canonical_serializer.cpp" \
  -o "$ROOT/bin/p150_embeddinggemma_l1.new" "${LDFLAGS[@]}"
mv -f "$ROOT/bin/p150_embeddinggemma_l1.new" "$ROOT/bin/p150_embeddinggemma_l1"
echo "[P150-EG-BUILD] Built $ROOT/bin/p150_embeddinggemma_l1 OK"
