#!/bin/bash
# add_custom 端到端验证脚本：
#   1. 构建算子工程（可选）
#   2. 生成测试数据
#   3. 提示在目标环境执行算子得到 result.bin
#   4. 校验结果
# 用法: bash scripts/run_test.sh [shape] [skip-build]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
DATA_DIR="${ROOT_DIR}/data"
SHAPE="${1:-2,8}"
SKIP_BUILD="${2:-0}"

cd "${ROOT_DIR}"

if [ "${SKIP_BUILD}" != "1" ]; then
    echo "[1/4] Building operator..."
    bash build.sh
else
    echo "[1/4] Skip build."
fi

echo "[2/4] Generating test data (shape=${SHAPE})..."
python3 scripts/gen_data.py --shape "${SHAPE}" --out "${DATA_DIR}"

echo "[3/4] Run the operator on the target device to produce:"
echo "      ${DATA_DIR}/result.bin"
echo "      (在昇腾目标环境中执行算子, 将 z 输出写入该文件后继续)"

RESULT="${DATA_DIR}/result.bin"
if [ ! -f "${RESULT}" ]; then
    echo "[4/4] result.bin 不存在, 跳过校验。算子执行后请重新运行:"
    echo "      bash scripts/verify_result.py --data-dir ${DATA_DIR} --result ${RESULT}"
    exit 0
fi

echo "[4/4] Verifying..."
python3 scripts/verify_result.py --data-dir "${DATA_DIR}" --result "${RESULT}"
