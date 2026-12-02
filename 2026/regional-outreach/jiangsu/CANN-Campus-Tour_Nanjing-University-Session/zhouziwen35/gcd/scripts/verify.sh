#!/bin/bash
# gcd123 算子验证脚本
# 用法: bash scripts/verify.sh
# 步骤: 1) 构建算子  2) 运行 CPU 侧参考自检（如已部署算子可扩展为实算比对）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="$(dirname "${SCRIPT_DIR}")"

echo "==== [1/2] 构建算子 ===="
bash "${PROJ_DIR}/build.sh"

echo "==== [2/2] 运行参考实现自检 ===="
python3 "${SCRIPT_DIR}/test_gcd123.py"

echo "verify.sh: 全部步骤完成。"
