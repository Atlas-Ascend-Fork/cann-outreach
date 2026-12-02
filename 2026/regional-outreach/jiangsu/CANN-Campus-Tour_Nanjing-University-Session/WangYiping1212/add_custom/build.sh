#!/usr/bin/env bash
# add_custom 算子一键编译 + 部署脚本
# 必须在安装了 CANN 的 AI 处理器环境中运行
# 用法: ./build.sh [soc_series]    例如: ./build.sh ascend910b
set -e

SOC_SERIES=${1:-ascend910b}

# 1. 加载 CANN 环境变量（如与你的安装路径不一致，请修改此路径）
source /usr/local/Ascend/cann/set_env.sh

# 2. 配置与编译
cmake -S . -B build -DASCEND_SOC_SERIES=${SOC_SERIES}
cmake --build build --target binary package --parallel 8

# 3. 部署算子包
./build/custom_opp_*.run

echo "build & install success"
echo "operator package installed under \$ASCEND_OPP_PATH/vendors/customize/"
echo "remember to export: LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:\$LD_LIBRARY_PATH"
