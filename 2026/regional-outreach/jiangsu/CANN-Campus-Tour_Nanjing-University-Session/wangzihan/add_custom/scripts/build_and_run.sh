#!/usr/bin/env bash
# =============================================================================
# add_custom 一键构建并运行验证脚本
#
# 用法: bash scripts/build_and_run.sh [SOC_SERIES]
#   1) 调用根目录 build.sh 完成算子构建
#   2) 调用 scripts/run_test.py 完成功能验证
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "===== 第 1 步：构建算子 ====="
bash "${ROOT_DIR}/build.sh" "${1:-}"

echo ""
echo "===== 第 2 步：运行功能验证 ====="
python3 "${SCRIPT_DIR}/run_test.py" "$@"
