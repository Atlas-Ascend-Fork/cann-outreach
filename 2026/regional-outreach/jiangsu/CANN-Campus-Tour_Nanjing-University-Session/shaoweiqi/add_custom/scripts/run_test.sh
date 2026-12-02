#!/bin/bash
# ============================================================================
# add_custom 算子验证脚本 (shell 封装)
# 功能: 调用 scripts/run_test.py 验证编译生成的算子
#
# 用法:
#   bash scripts/run_test.sh
#   bash scripts/run_test.sh build/libadd_custom.so 256,256
#
# 参数:
#   $1  算子 .so 路径 (默认 build/libadd_custom.so)
#   $2  输入 2 维 shape N2,N1 (默认 256,256)
#   $3  随机数种子 (默认 0)
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

OP_PATH="${1:-build/libadd_custom.so}"
SHAPE="${2:-256,256}"
SEED="${3:-0}"

if [ ! -f "${OP_PATH}" ]; then
    echo "[ERROR] 未找到算子 .so: ${OP_PATH}"
    echo "请先执行 bash build.sh 编译算子。"
    exit 1
fi

python3 "${SCRIPT_DIR}/run_test.py" \
    --op_path "${OP_PATH}" \
    --shape "${SHAPE}" \
    --seed "${SEED}"
