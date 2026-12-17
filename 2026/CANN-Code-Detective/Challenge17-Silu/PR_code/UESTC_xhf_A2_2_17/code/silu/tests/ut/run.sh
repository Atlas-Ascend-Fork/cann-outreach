#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="$ROOT/tests/ut/build"
KERNEL_UT="${ENABLE_INNER_KERNEL_UT:-OFF}"
cmake -S "$ROOT/tests/ut" -B "$BUILD" -DGTEST_SOURCE_DIR="${GTEST_SOURCE_DIR:-}" -DENABLE_INNER_KERNEL_UT="$KERNEL_UT"
cmake --build "$BUILD" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
"$BUILD/op_host/silu_op_host_ut"
case "${KERNEL_UT^^}" in
    ON|1|YES|TRUE|Y)
        export SAMPLE_DIR="$ROOT/samples/build-cpu"
        python3 "$ROOT/samples/sample.py" generate --directory "$SAMPLE_DIR"
        "$BUILD/op_kernel/silu_op_kernel_ut"
        python3 "$ROOT/samples/sample.py" verify --directory "$SAMPLE_DIR"
        ;;
esac
if [ -x "$BUILD/op_api/silu_op_api_ut" ]; then
    export ASCEND_CUSTOM_OPP_PATH="$ROOT/build/packages/vendors/silu_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    "$BUILD/op_api/silu_op_api_ut"
fi
