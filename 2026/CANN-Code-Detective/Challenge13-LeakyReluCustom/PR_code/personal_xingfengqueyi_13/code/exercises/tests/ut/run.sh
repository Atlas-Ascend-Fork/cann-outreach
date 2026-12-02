#!/bin/bash
# leakyrelu 算子 UT 测试执行脚本

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="$ROOT/tests/ut/build"

if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=/usr/local/Ascend/cann
fi

# tikicpulib（CPU 仿真）运行依赖的库路径：
#   libpem_davinci.so 等仿真库在 9.0 x86 布局下位于 x86_64-linux/simulator/dav_2201（910B）/dav_1001（310）
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/compiler/lib64:${ASCEND_HOME_PATH}/tools/tikicpulib/lib:${ASCEND_HOME_PATH}/tools/tikicpulib/lib/Ascend910B1:${ASCEND_HOME_PATH}/x86_64-linux/simulator/dav_2201/lib:${ASCEND_HOME_PATH}/x86_64-linux/simulator/dav_1001/lib:${ASCEND_HOME_PATH}/aarch64-linux/simulator/Ascend910B1/lib:${ASCEND_HOME_PATH}/x86_64-linux/lib64:${ASCEND_HOME_PATH}/aarch64-linux/lib64:${LD_LIBRARY_PATH:-}

cmake -S "$ROOT/tests/ut" -B "$BUILD"
cmake --build "$BUILD" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"

echo "========================================"
echo "执行 op_host UT"
echo "========================================"
"$BUILD/op_host/leakyrelu_op_host_ut"

echo "========================================"
echo "生成 Kernel UT 测试数据并执行 op_kernel UT"
echo "========================================"
python3 "$ROOT/samples/sample.py" generate --directory "$ROOT/samples/build-cpu"
export SAMPLE_DIR="$ROOT/samples/build-cpu"
"$BUILD/op_kernel/leakyrelu_op_kernel_ut"

echo "========================================"
echo "精度比对"
echo "========================================"
python3 "$ROOT/samples/sample.py" verify --directory "$SAMPLE_DIR"

echo "所有 UT 通过"
