#!/bin/bash
# add_custom 算子工程构建入口
# 用法: ./build.sh [soc_version] [target]
#   soc_version: NPU 型号，如 Ascend910B1 / Ascend910 / Ascend310P3，默认 Ascend910B1
#   target:      编译目标，可选 build / install / clean，默认 install

set -e
PROJECT_DIR=$(cd "$(dirname "$0")" && pwd)
SOC_VERSION=${1:-Ascend910B1}
TARGET=${2:-install}

if [ "$SOC_VERSION" = "-h" ] || [ "$SOC_VERSION" = "--help" ]; then
    echo "Usage: bash build.sh [soc_version] [target]"
    exit 0
fi

ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
if [ ! -d "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] 请先安装 CANN Toolkit 或设置 ASCEND_HOME_PATH"
    exit 1
fi

BUILD_DIR=${PROJECT_DIR}/build
mkdir -p ${BUILD_DIR}

# 1. 编译 Host 侧算子库
cmake -S ${PROJECT_DIR} -B ${BUILD_DIR} \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH=${ASCEND_HOME_PATH}
cmake --build ${BUILD_DIR} -j$(nproc)

# 2. 编译 Kernel 侧自定义算子（aoc 编译，生成 .o 并打包为 .air/.o 文件）
AOC=${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin/aoc
if [ -x "$AOC" ]; then
    mkdir -p ${BUILD_DIR}/out
    $AOC \
        --aicore -O2 \
        --soc-version=${SOC_VERSION} \
        -I ${PROJECT_DIR}/op_kernel \
        -o ${BUILD_DIR}/out/add_custom \
        ${PROJECT_DIR}/op_kernel/add_custom.cpp
    echo "[INFO] Kernel 编译完成: ${BUILD_DIR}/out/add_custom.o"
else
    echo "[WARN] 未找到 aoc 编译器，跳过 Kernel 编译（仅编译 Host 侧）"
fi

# 3. 执行目标
case ${TARGET} in
    build)
        echo "[INFO] 编译完成"
        ;;
    install)
        cmake --install ${BUILD_DIR} --prefix ${BUILD_DIR}/out
        echo "[INFO] 编译并安装完成: ${BUILD_DIR}/out"
        ;;
    clean)
        rm -rf ${BUILD_DIR}
        echo "[INFO] 清理完成"
        ;;
    *)
        echo "[ERROR] 未知 target: ${TARGET}（可选 build / install / clean）"
        exit 1
        ;;
esac
