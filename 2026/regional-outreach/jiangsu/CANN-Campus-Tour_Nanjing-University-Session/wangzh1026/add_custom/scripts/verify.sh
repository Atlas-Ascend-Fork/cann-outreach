#!/usr/bin/env bash
# add_custom 算子一键验证脚本：先构建，再运行测试
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "==> 步骤 1/2：构建算子"
bash "${PROJECT_ROOT}/build.sh"

echo
echo "==> 步骤 2/2：运行验证测试"
python3 "${PROJECT_ROOT}/scripts/test_add_custom.py"

echo
echo "验证流程结束。"
