#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh [目标AI处理器系列，如 ascend910b]
set -e

SOC=${1:-ascend910b}

cd "$(dirname "$0")"

cmake -S . -B build -DASCEND_SOC_SERIES=${SOC}
cmake --build build --target binary package --parallel 8

echo "构建完成，算子安装包位于 build/ 目录。"
