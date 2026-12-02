#!/bin/bash
# ReLU 自定义算子编译脚本
# 用法:
#   bash build.sh        # NPU (Atlas A2 / Ascend 910 系列) 编译
#   bash build.sh cpu    # CPU 调试模式编译 (ASCENDC_CPU_DEBUG)
set -e

BUILD_DIR=build
MODE="npu"
if [ "$1" = "cpu" ]; then
    MODE="cpu"
fi

# CANN 包路径（按实际安装位置修改或用环境变量 ASCEND_CANN_PACKAGE_PATH）
if [ -z "$ASCEND_CANN_PACKAGE_PATH" ]; then
    export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

# CPU 调试模式需要加载 CANN 环境变量
if [ "$MODE" = "cpu" ]; then
    source ${ASCEND_CANN_PACKAGE_PATH}/set_env.sh
fi

mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

if [ "$MODE" = "cpu" ]; then
    cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_CPU_DEBUG=ON
else
    cmake .. -DCMAKE_BUILD_TYPE=Release
fi
make -j8

echo "========================================"
echo "Build finished (${MODE} mode)."
echo "Output: $(pwd)/librelu_custom.so"
echo "========================================"
