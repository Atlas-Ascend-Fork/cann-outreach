#!/bin/bash
# 仅支持在安装了 CANN 开发环境的昇腾机器上执行
# 用法: ./build.sh <soc_version，如 Ascend910B1>
set -e

SOC_VERSION=${1:-Ascend910B1}
CUSTOM_OPP="./build_out/custom_opp_${SOC_VERSION}"

rm -rf build_out
mkdir -p build_out

# 一键编译自定义算子包（内核 + host side tiling/def）
opmaker -i . -c ${SOC_VERSION} -o build_out

echo "编译完成，算子包目录: ${CUSTOM_OPP}"
echo "部署: cp -r ${CUSTOM_OPP} $ASCEND_HOME_PATH/opp/vendors/"
