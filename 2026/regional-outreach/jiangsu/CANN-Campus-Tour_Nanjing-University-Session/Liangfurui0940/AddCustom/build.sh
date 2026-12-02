#!/bin/bash
# add_custom 算子构建脚本
# 前置条件：已安装 CANN 并加载环境变量 source /usr/local/Ascend/cann/set_env.sh
# 用法：./build.sh [AI处理器系列]，默认 ascend910b
# 例如：./build.sh ascend910b
set -e

SOC=${1:-ascend910b}

cmake -S . -B build -DASCEND_SOC_SERIES=${SOC}
cmake --build build --target binary package --parallel 8

echo "构建完成，算子包：build/custom_opp_*.run"
echo "部署：./build/custom_opp_*.run"
