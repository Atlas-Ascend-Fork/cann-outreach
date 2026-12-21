#!/bin/bash
# 算子验证脚本：加载编译产物并执行 Python 测试
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${PROJECT_ROOT}/build_out"

if [ ! -f "${BUILD_DIR}/libascend_plugin.so" ] && [ ! -f "${BUILD_DIR}/libop_host.so" ]; then
    echo "ERROR: 编译产物不存在，请先执行 ./build.sh"
    exit 1
fi

export LD_LIBRARY_PATH="${BUILD_DIR}:${LD_LIBRARY_PATH}"
export ASCEND_OPP_PATH="${BUILD_DIR}"

echo "Running add_custom operator tests..."
python3 "${SCRIPT_DIR}/test_add_custom.py"
echo "All tests passed."