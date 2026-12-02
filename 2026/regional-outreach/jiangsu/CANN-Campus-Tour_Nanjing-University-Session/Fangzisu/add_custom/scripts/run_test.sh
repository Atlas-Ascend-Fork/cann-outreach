#!/bin/bash
# =============================================================================
# run_test.sh - add_custom 算子验证辅助脚本
#
# 用法：
#   bash scripts/run_test.sh [N2 N1]
#   默认形状为 8 2048（totalLength=16384，满足默认 Tiling 约束）。
#
# 说明：先执行 build.sh 完成构建，再运行 Python 验证脚本。
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"

# 算子包输出目录（build.sh 的产物）。
OP_PKG_PATH="${ROOT_DIR}/build"

# 形状参数（缺省 8 2048）。
N2="${1:-8}"
N1="${2:-2048}"

if [ ! -d "${OP_PKG_PATH}" ]; then
    echo "[ERROR] 未找到算子包目录 ${OP_PKG_PATH}，请先执行: ./build.sh" >&2
    exit 1
fi

echo "==> 算子包目录 : ${OP_PKG_PATH}"
echo "==> 测试形状   : [${N2}, ${N1}]"

python3 "${SCRIPT_DIR}/test_add_custom.py" \
    --op-pkg-path "${OP_PKG_PATH}" \
    --shape "${N2}" "${N1}"
