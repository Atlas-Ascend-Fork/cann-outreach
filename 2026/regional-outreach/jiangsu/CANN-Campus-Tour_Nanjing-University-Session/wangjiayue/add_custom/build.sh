#!/bin/bash
# ============================================================================
# add_custom 算子构建入口
#
# 用法：
#   bash build.sh                          # 使用默认 SoC（Ascend910B1）
#   SOC_VERSION=Ascend310P3 bash build.sh  # 指定 SoC 型号
#
# 产物：
#   build_out/ 目录，包含算子 .run 自安装包等
# ============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR=${SCRIPT_DIR}/build_out

# 定位 CANN 软件包路径：优先使用环境变量 ASCEND_HOME_PATH，其次默认路径
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
else
    ASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH}
fi
echo "CANN 软件包路径: ${ASCEND_CANN_PACKAGE_PATH}"

# 加载 CANN 环境变量（编译器、库路径等）
source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash

# 目标 SoC 型号
SOC_VERSION=${SOC_VERSION:-Ascend910B1}
echo "目标 SoC 型号: ${SOC_VERSION}"

# CMake 配置 + 构建
rm -rf ${BUILD_DIR}
mkdir -p ${BUILD_DIR}
cmake -B ${BUILD_DIR} -S ${SCRIPT_DIR} \
    -DASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} \
    -DSOC_VERSION=${SOC_VERSION} \
    -DCMAKE_BUILD_TYPE=Release

cmake --build ${BUILD_DIR} --target binary -j$(nproc)
cmake --build ${BUILD_DIR} --target package -j$(nproc)

echo "=========================================="
echo "构建完成，产物位于: ${BUILD_DIR}"
echo "安装算子包: bash build.sh install 或运行 build_out 下的 .run 包"
