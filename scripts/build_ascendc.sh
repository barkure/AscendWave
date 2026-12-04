#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ascendwave_cann="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}"
ascendwave_arch="${ASCENDWAVE_ARCH:-dav-2201}"
ascendwave_prefetch="${ASCENDWAVE_PREFETCH_NEXT:-0}"
[[ "$ascendwave_prefetch" == 0 || "$ascendwave_prefetch" == 1 ]] || { echo 'ASCENDWAVE_PREFETCH_NEXT must be 0 or 1' >&2; exit 2; }
mkdir -p build
"$ascendwave_cann/bin/bisheng" -std=c++17 -shared -fPIC -O2 -ffp-contract=off \
  -x asc --npu-arch="$ascendwave_arch" -DAW_SCALAR_PREFETCH_NEXT="$ascendwave_prefetch" -I"$ascendwave_cann/include" \
  src/ascendwave/csrc/runtime.cpp \
  src/ascendwave/csrc/scalar3d.cpp \
  src/ascendwave/csrc/scalar2d.cpp \
  src/ascendwave/csrc/maxwell2d.cpp \
  src/ascendwave/csrc/maxwell3d.cpp \
  src/ascendwave/csrc/elastic2d.cpp \
  src/ascendwave/csrc/elastic3d.cpp \
  -L"$ascendwave_cann/lib64" -lascendcl \
  -Wl,-rpath,"$ascendwave_cann/lib64" -o build/libascendwave.so
