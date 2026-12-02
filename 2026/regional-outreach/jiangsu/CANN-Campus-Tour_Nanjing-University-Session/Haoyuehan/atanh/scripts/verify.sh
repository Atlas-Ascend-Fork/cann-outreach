#!/usr/bin/env bash
# atanh 算子端到端验证脚本
# 流程: 构建算子包 -> 执行 python 功能验证
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"

echo "================ 1/2 构建算子 ================"
bash "${ROOT_DIR}/build.sh"

echo "================ 2/2 功能验证 ================"
python3 "${SCRIPT_DIR}/test_atanh.py" "$@"
