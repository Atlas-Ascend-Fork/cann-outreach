#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="$ROOT/tests/ut/build"
cmake -S "$ROOT/tests/ut" -B "$BUILD" -DGTEST_SOURCE_DIR="${GTEST_SOURCE_DIR:-}"
cmake --build "$BUILD" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
"$BUILD/op_host/leakyrelu_op_host_ut"
"$BUILD/op_kernel/leakyrelu_op_kernel_ut"
