#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# add_custom 算子构建 + 验证入口
#
# 用法：
#   source <CANN路径>/set_env.sh
#   bash scripts/run_test.sh

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "[1/2] 构建 add_custom 算子..."
bash "${PROJECT_ROOT}/build.sh"

echo ""
echo "[2/2] 运行验证脚本..."
python3 "${PROJECT_ROOT}/scripts/verify_add_custom.py"
