#!/usr/bin/env bash
# Relu算子工程编译脚本（Linux + CANN环境）
# 使用前先加载CANN环境变量，例如：
#   source /usr/local/Ascend/cann/set_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

cmake -S . -B build
cmake --build build --target binary package --parallel 8

echo "编译完成，算子安装包: build/custom_opp_*.run"
echo "部署: bash scripts/deploy.sh"
