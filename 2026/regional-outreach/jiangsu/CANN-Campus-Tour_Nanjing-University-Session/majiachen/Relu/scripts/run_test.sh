#!/bin/bash
# =============================================================================
# run_test.sh - Relu 算子端到端验证脚本
# 前置条件: 已通过 build.sh 构建并用 install.sh 安装算子
# 用法:    bash scripts/run_test.sh
# =============================================================================
set -e
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${REPO_DIR}/scripts/data"
mkdir -p "${DATA_DIR}"

echo "[1/3] 生成测试数据 [2,4,8,16] float16 ..."
python3 "${REPO_DIR}/scripts/gen_data.py" --n4 2 --n3 4 --n2 8 --n1 16 \
    --out "${DATA_DIR}/input.bin"

echo "[2/3] 使用 acl / atc 执行算子 ..."
echo "      (请使用与 CANN 版本配套的推理执行入口运行 Relu 算子,"
echo "       输入 ${DATA_DIR}/input.bin, 输出写入 ${DATA_DIR}/output.bin)"

echo "[3/3] 校验输出 ..."
python3 "${REPO_DIR}/scripts/verify_result.py" \
    --output "${DATA_DIR}/output.bin" \
    --expected "${DATA_DIR}/input_expected.npy"
