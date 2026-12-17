#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="$ROOT/tests/ut/build"
kernel_ut="${ENABLE_INNER_KERNEL_UT:-OFF}"
case "$kernel_ut" in
    ON|OFF) ;;
    *) echo "ENABLE_INNER_KERNEL_UT must be ON or OFF" >&2; exit 2 ;;
esac
cmake_args=(-DGTEST_SOURCE_DIR="${GTEST_SOURCE_DIR:-}" -DENABLE_INNER_KERNEL_UT="$kernel_ut")
if [[ -n "${SOC_VERSION:-}" ]]; then
    cmake_args+=(-DSOC_VERSION="$SOC_VERSION")
fi
cmake -S "$ROOT/tests/ut" -B "$BUILD" "${cmake_args[@]}"
cmake --build "$BUILD" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
"$BUILD/op_host/addcmul_op_host_ut"
if [[ "$kernel_ut" == ON ]]; then
    "$BUILD/op_kernel/addcmul_op_kernel_ut"
else
    echo "CPU Kernel UT skipped (ENABLE_INNER_KERNEL_UT=OFF)"
fi
if [ -x "$BUILD/op_api/addcmul_op_api_ut" ]; then
    export ASCEND_CUSTOM_OPP_PATH="$ROOT/build/packages/vendors/addcmul_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    "$BUILD/op_api/addcmul_op_api_ut"
fi
