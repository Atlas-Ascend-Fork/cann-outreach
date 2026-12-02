#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="$ROOT/tests/ut/build"
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:$ASCEND_HOME_PATH/compiler/lib64:$ASCEND_HOME_PATH/tools/tikicpulib/lib:$ASCEND_HOME_PATH/tools/tikicpulib/lib/Ascend910B1:$ASCEND_HOME_PATH/aarch64-linux/simulator/Ascend910B1/lib:${LD_LIBRARY_PATH:-}"
cmake -S "$ROOT/tests/ut" -B "$BUILD" -DGTEST_SOURCE_DIR="${GTEST_SOURCE_DIR:-}"
cmake --build "$BUILD" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
"$BUILD/op_host/addcmul_op_host_ut"
python3 "$ROOT/samples/sample.py" generate --directory "$ROOT/samples/build-cpu"
export SAMPLE_DIR="$ROOT/samples/build-cpu"
"$BUILD/op_kernel/addcmul_op_kernel_ut"
python3 "$ROOT/samples/sample.py" verify --directory "$SAMPLE_DIR"
if [ -x "$BUILD/op_api/addcmul_op_api_ut" ]; then
    export ASCEND_CUSTOM_OPP_PATH="$ROOT/build/packages/vendors/addcmul_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    "$BUILD/op_api/addcmul_op_api_ut"
fi
