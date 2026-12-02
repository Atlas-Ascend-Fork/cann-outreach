#!/usr/bin/env bash
# 运行 AddCustom 算子测试（依赖 CANN 提供的测试框架/算子测试工具）
# 用法: bash scripts/run_test.sh [BUILD_DIR]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${PROJECT_DIR}/build}"

source "${SCRIPT_DIR}/setup_env.sh"

if [[ ! -d "${BUILD_DIR}" ]]; then
    echo "[ERROR] 未找到构建目录 ${BUILD_DIR}，请先执行: bash scripts/build_op.sh"
    exit 1
fi

# 若 CANN 提供了算子测试脚本，可在此调用；
# 否则使用自定义测试工具（例如 pytest / 自定义 Python 用例）
if [[ -n "${ASCEND_OP_TEST_TOOL:-}" ]]; then
    "${ASCEND_OP_TEST_TOOL}" "${BUILD_DIR}"
else
    echo "[INFO] 未设置 ASCEND_OP_TEST_TOOL，跳过自动测试。"
    echo "[INFO] 请根据实际 CANN 版本执行对应的算子测试命令。"
fi
