#!/bin/bash
# =====================================================================
# Gcd123 自定义算子 构建入口 (AscendC)
#
# 用法:
#   ./build.sh                 # 编译 + 打 run 包 + 安装
#   ./build.sh --no-install    # 只编译 + 打 run 包 (不安装)
#
# 环境:
#   依赖已安装的 CANN (Linux x86_64/aarch64)
#   CANN 路径默认 /usr/local/Ascend/cann, 可用 ASCEND_HOME_PATH 覆盖
#   目标芯片默认 ascend910b, 可用 SOC_SERIES 覆盖
#   (需与 op_host/gcd123.cpp 中 AddConfig("...") 保持一致)
# =====================================================================
set -e

INSTALL_OP="True"
if [ "$1" == "--no-install" ]; then
    INSTALL_OP="False"
fi

if [ ! $ASCEND_HOME_PATH ]; then
    ASCEND_HOME_PATH=/usr/local/Ascend/cann
fi

if [ ! -d "$ASCEND_HOME_PATH" ]; then
    echo "ERROR: CANN not found at $ASCEND_HOME_PATH, please export ASCEND_HOME_PATH first"
    exit 1
fi

source "$ASCEND_HOME_PATH/bin/setenv.bash"
export ASCEND_TENSOR_COMPILER_INCLUDE=$ASCEND_HOME_PATH/compiler/include

# Tiling 编译期依赖 mmpa 库 (按架构选择)
if [ -f "${ASCEND_HOME_PATH}/x86_64-linux/lib64/libmmpa.so" ]; then
    export LD_PRELOAD=${ASCEND_HOME_PATH}/x86_64-linux/lib64/libmmpa.so
elif [ -f "${ASCEND_HOME_PATH}/aarch64-linux/lib64/libmmpa.so" ]; then
    export LD_PRELOAD=${ASCEND_HOME_PATH}/aarch64-linux/lib64/libmmpa.so
fi

# 目标芯片系列 (与 op_host/gcd123.cpp 中 AddConfig 保持一致)
SOC="${SOC_SERIES:-ascend910b}"

BUILD_DIR="build_out"

cmake -S . -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_SOC_SERIES="$SOC" \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
    -Dvendor_name=customize

cmake --build "$BUILD_DIR" --target binary -j$(nproc)
cmake --build "$BUILD_DIR" --target package -j$(nproc)

if [ "$INSTALL_OP" == "True" ]; then
    cd "$BUILD_DIR"
    OS_ID=$(cat /etc/os-release | grep "^ID=" | awk -F= '{print $2}')
    OS_ID=$(echo $OS_ID | sed -e 's/^"//' -e 's/"$//')
    arch=$(uname -m)
    RUN_PKG="custom_opp_${OS_ID}_${arch}.run"
    if [ ! -f "$RUN_PKG" ]; then
        echo "ERROR: run package $RUN_PKG not found, please check build_out:"
        ls -l
        exit 1
    fi
    ./"$RUN_PKG" --quiet
    echo "INFO: install custom op run package success!"
fi
