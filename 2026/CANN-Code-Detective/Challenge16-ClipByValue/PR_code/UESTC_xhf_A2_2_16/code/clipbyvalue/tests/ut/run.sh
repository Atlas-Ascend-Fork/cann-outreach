#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="$ROOT/tests/ut/build"
kernel_ut=${ENABLE_INNER_KERNEL_UT:-OFF}
kernel_ut="${kernel_ut^^}"
case "$kernel_ut" in
    ON|OFF) ;;
    *) echo "[ERROR] ENABLE_INNER_KERNEL_UT must be ON or OFF" >&2; exit 2 ;;
esac
cmake -S "$ROOT/tests/ut" -B "$BUILD" -DGTEST_SOURCE_DIR="${GTEST_SOURCE_DIR:-}" \
    -DENABLE_INNER_KERNEL_UT="$kernel_ut"
cmake --build "$BUILD" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
"$BUILD/op_host/clip_by_value_op_host_ut"
if [[ "$kernel_ut" == ON ]]; then
    export SAMPLE_DIR="$ROOT/samples/build-cpu"
    python3 "$ROOT/samples/sample.py" generate --directory "$SAMPLE_DIR"
    "$BUILD/op_kernel/clip_by_value_op_kernel_ut"
    python3 "$ROOT/samples/sample.py" verify --directory "$SAMPLE_DIR"
else
    echo "[SKIPPED] ClipByValue kernel UT (set ENABLE_INNER_KERNEL_UT=ON to run)"
fi
if [ -x "$BUILD/op_api/clip_by_value_op_api_ut" ]; then
    export ASCEND_CUSTOM_OPP_PATH="$ROOT/build/packages/vendors/clip_by_value_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    "$BUILD/op_api/clip_by_value_op_api_ut"
fi
