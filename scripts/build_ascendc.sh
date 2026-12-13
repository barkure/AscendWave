#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# ASCENDWAVE_ARCH selects the BiSheng --npu-arch target (default: dav-2201).
# - Atlas A2 (Ascend 910B1-B4, Ascend 910B2C) and Atlas A3 (Ascend 910_93)
#   both target DAV_2201 (dav-2201).
# - Atlas A5 (Ascend 950PR, Ascend 950DT) targets DAV_3510; pass the target
#   CANN SDK architecture flag such as dav-3510 (or compiler arch-token dav-c310
#   depending on the installed CANN release).
ascendwave_cann="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}"
ascendwave_arch="${ASCENDWAVE_ARCH:-dav-2201}"
ascendwave_prefetch="${ASCENDWAVE_PREFETCH_NEXT:-0}"

[[ "$ascendwave_prefetch" == 0 || "$ascendwave_prefetch" == 1 ]] || {
  echo 'ASCENDWAVE_PREFETCH_NEXT must be 0 or 1' >&2
  exit 2
}

hccl_header="$ascendwave_cann/include/hccl/hccl.h"
hccl_lib="$ascendwave_cann/lib64/libhccl.so"
if [[ ! -f "$hccl_header" || ! -f "$hccl_lib" ]]; then
  echo "Missing required CANN HCCL files: expected $hccl_header and $hccl_lib." >&2
  echo "Source CANN's set_env.sh (or set ASCEND_HOME_PATH) with HCCL installed and rebuild." >&2
  exit 2
fi

extra_flags=()

case "$ascendwave_arch" in
  dav-3510*|dav-c310*)
    extra_flags+=("-DAW_ARCH_DAV3510=1")
    ;;
esac

# Probe optional aclrtDevAttr enumerators against the installed CANN headers so
# builds remain portable across CANN 8.x and 9.x SDKs.
acl_probe_dirs=()
[[ -d "$ascendwave_cann/include/acl" ]] && acl_probe_dirs+=("$ascendwave_cann/include/acl")
[[ -d "$ascendwave_cann/include/runtime" ]] && acl_probe_dirs+=("$ascendwave_cann/include/runtime")
if [[ ${#acl_probe_dirs[@]} -gt 0 ]]; then
  if grep -Rqw ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE "${acl_probe_dirs[@]}" 2>/dev/null; then
    extra_flags+=("-DAW_HAS_ACL_UBUF_ATTR=1")
  fi
  if [[ -f "$ascendwave_cann/include/acl/acl_rt.h" ]]; then
    if ! grep -Rqw ACL_DEV_ATTR_CUBE_CORE_NUM "${acl_probe_dirs[@]}" 2>/dev/null; then
      extra_flags+=("-DAW_DISABLE_ACL_CUBE_ATTR=1")
    fi
    if ! grep -Rqw ACL_DEV_ATTR_AICORE_CORE_NUM "${acl_probe_dirs[@]}" 2>/dev/null; then
      extra_flags+=("-DAW_DISABLE_ACL_AICORE_ATTR=1")
    fi
  fi
fi

# Unified build compiles all single-card and 3D Z-slab DD units together into
# build/libascendwave.so. If a specific CANN release encounters fatbin link
# issues across all units, compile elastic3d_dd_npu.cpp, maxwell3d_dd_npu.cpp,
# and scalar3d_dd_npu.cpp standalone with runtime.cpp and point
# ASCENDWAVE_DD_LIBRARY to the resulting shared object.
mkdir -p build
"$ascendwave_cann/bin/bisheng" -std=c++17 -shared -fPIC -O2 -ffp-contract=off \
  -Wno-ignored-attributes \
  -x asc --npu-arch="$ascendwave_arch" -DAW_SCALAR_PREFETCH_NEXT="$ascendwave_prefetch" \
  ${extra_flags[@]+"${extra_flags[@]}"} \
  -I"$ascendwave_cann/include" \
  src/ascendwave/csrc/runtime.cpp \
  src/ascendwave/csrc/hccl_comm.cpp \
  src/ascendwave/csrc/scalar3d.cpp \
  src/ascendwave/csrc/scalar2d.cpp \
  src/ascendwave/csrc/maxwell2d.cpp \
  src/ascendwave/csrc/maxwell3d.cpp \
  src/ascendwave/csrc/elastic2d.cpp \
  src/ascendwave/csrc/elastic3d.cpp \
  src/ascendwave/csrc/elastic3d_dd_npu.cpp \
  src/ascendwave/csrc/maxwell3d_dd_npu.cpp \
  src/ascendwave/csrc/scalar3d_dd_npu.cpp \
  -L"$ascendwave_cann/lib64" -lascendcl -lhccl \
  -Wl,-rpath,"$ascendwave_cann/lib64" -o build/libascendwave.so
