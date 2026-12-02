#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="$ROOT/tests/ut/build"
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:$ASCEND_HOME_PATH/compiler/lib64:$ASCEND_HOME_PATH/tools/tikicpulib/lib:$ASCEND_HOME_PATH/tools/tikicpulib/lib/Ascend910B1:$ASCEND_HOME_PATH/aarch64-linux/simulator/Ascend910B1/lib:${LD_LIBRARY_PATH:-}"
cmake -S "$ROOT/tests/ut" -B "$BUILD" -DGTEST_SOURCE_DIR="${GTEST_SOURCE_DIR:-}"
cmake --build "$BUILD" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
"$BUILD/op_host/less_equal_op_host_ut"
cd "$BUILD/op_kernel"
./less_equal_op_kernel_ut
