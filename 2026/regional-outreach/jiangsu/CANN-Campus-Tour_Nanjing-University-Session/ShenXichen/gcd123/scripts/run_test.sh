#!/bin/bash
# ============================================================================
# gcd123 算子测试运行脚本
#
# 功能:
#   1. 若尚未构建(工程根目录下没有 output/ 产物), 先自动执行 build.sh 构建;
#   2. 运行 scripts/test_gcd123.py, 在 NPU 上验证算子结果。
#
# 用法:
#   bash scripts/run_test.sh [NPU设备号]   # NPU 设备号默认为 0
# ============================================================================
set -e

BUILD_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ ! -d "${BUILD_ROOT}/output" ] || [ -z "$(ls -A "${BUILD_ROOT}/output" 2>/dev/null)" ]; then
    echo "[run_test] 未检测到算子产物, 先执行构建: bash build.sh"
    bash "${BUILD_ROOT}/build.sh"
fi

python3 "${BUILD_ROOT}/scripts/test_gcd123.py" "$@"
