#!/bin/bash
# atanh_custom 算子编译脚本
# 依赖：CANN Toolkit（ccec 编译器），需先 source CANN 的 set_env.sh：
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -e

CUR_DIR=$(dirname "$(readlink -f "$0")")
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
CCEC=${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin/ccec
BUILD_DIR=${CUR_DIR}/build

mkdir -p ${BUILD_DIR}

echo "[INFO] 编译 kernel（设备侧）..."
${CCEC} \
    -I${CUR_DIR} \
    -I${ASCEND_HOME_PATH}/include \
    -I${ASCEND_HOME_PATH}/include/tiling \
    -std=c++17 \
    --backend=CCE_CPU \
    ${CUR_DIR}/kernel/KernelAtanhCustom.cpp \
    -o ${BUILD_DIR}/atanh_custom.o

echo "[INFO] 编译 host 主程序..."
${CCEC} \
    -I${CUR_DIR} \
    -I${ASCEND_HOME_PATH}/include \
    -std=c++17 \
    ${CUR_DIR}/main.cpp ${BUILD_DIR}/atanh_custom.o \
    -L${ASCEND_HOME_PATH}/lib64 -lascendcl -lstdc++ \
    -o ${BUILD_DIR}/atanh_custom

echo "[INFO] 编译完成，可执行文件: ${BUILD_DIR}/atanh_custom"
