#!/bin/bash
# add_custom 算子工程编译脚本
# 前置：已安装 CANN 并加载环境变量（source /usr/local/Ascend/cann/set_env.sh）
# 用法：./build.sh [ascend_soc_series]
#   例如：./build.sh ascend910b

set -e

cd "$(dirname "$0")"

SOC_SERIES=${1:-ascend910b}
echo "Building add_custom operator for ${SOC_SERIES} ..."

cmake -S . -B build -DASCEND_SOC_SERIES=${SOC_SERIES}
cmake --build build --target binary package --parallel 8

echo "Build success. Operator package (.run) is in ./build/"
echo "Install with: ./build/custom_opp_*.run"
