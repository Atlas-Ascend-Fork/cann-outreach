#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="$ROOT/tests/ut/build"
KERNEL_UT="${ENABLE_INNER_KERNEL_UT:-ON}"
case "$KERNEL_UT" in
    ON|OFF) ;;
    *) echo "ENABLE_INNER_KERNEL_UT must be ON or OFF" >&2; exit 2 ;;
esac
cmake -S "$ROOT/tests/ut" -B "$BUILD" -DGTEST_SOURCE_DIR="${GTEST_SOURCE_DIR:-}" -DENABLE_INNER_KERNEL_UT="$KERNEL_UT"
cmake --build "$BUILD" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
"$BUILD/op_host/gelu_op_host_ut"
if [ "$KERNEL_UT" = ON ]; then
    python3 "$ROOT/samples/sample.py" generate --directory "$ROOT/samples/build-cpu"
    export SAMPLE_DIR="$ROOT/samples/build-cpu"
    "$BUILD/op_kernel/gelu_op_kernel_ut"
    python3 "$ROOT/samples/sample.py" verify --directory "$SAMPLE_DIR"
fi
if [ -x "$BUILD/op_api/gelu_op_api_ut" ]; then
    export ASCEND_CUSTOM_OPP_PATH="$ROOT/build/packages/vendors/gelu_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    "$BUILD/op_api/gelu_op_api_ut"
fi
