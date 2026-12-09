#!/bin/bash
# relu_custom 算子编译脚本
# 用法: bash build.sh [soc_version] [cann_package_path]
#   soc_version: AI处理器型号，如 ascend910b（默认）
#   cann_package_path: CANN包安装路径（默认 /usr/local/Ascend/ascend-toolkit/latest）
set -e

SOC_VERSION=${1:-ascend910b}
CANN_PATH=${2:-/usr/local/Ascend/ascend-toolkit/latest}

echo "SOC_VERSION : ${SOC_VERSION}"
echo "CANN_PATH   : ${CANN_PATH}"

mkdir -p build
cd build
cmake .. -DSOC_VERSION=${SOC_VERSION} -DASCEND_CANN_PACKAGE_PATH=${CANN_PATH}
make -j8
cd ..

echo "==================== build finished ===================="
echo "产物位置: build/ 目录"
