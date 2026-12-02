#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh [运行模式]
#   运行模式可选: Ascend910A / Ascend310B / Ascend910B 等，默认取系统 CANN 支持的默认型号
set -e

# 载入 CANN 环境变量
if [ -n "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=${ASCEND_HOME_PATH}
elif [ -n "$ASCEND_HOME" ]; then
    export ASCEND_HOME_PATH=${ASCEND_HOME}/latest
else
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

export DDK_PATH=${ASCEND_HOME_PATH}
export NPU_HOST_LIB=${DDK_PATH}/runtime

# 切换到脚本所在目录（工程根目录）
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

BUILD_DIR=build_out

# 1. Kernel 侧编译（AI CPU / AI Core Kernel -> .o）
echo "====== 编译 Kernel 侧 ======"
mkdir -p $BUILD_DIR/kernels
cd op_kernel
if [ -f "add_custom.cpp" ]; then
    $DDK_PATH/compiler/ccec/ccec -DKERNEL_ADD -I../op_host -I$NPU_HOST_LIB/include --target-soc-version=${1:-Ascend910B} \
        -c add_custom.cpp -o ../$BUILD_DIR/kernels/add_custom.o
fi
cd ..

# 2. Host 侧编译（CMake）
echo "====== 编译 Host 侧 ======"
mkdir -p $BUILD_DIR/host
cd $BUILD_DIR/host
cmake -DCMAKE_BUILD_TYPE=Release ../../
make -j8
cd ../..

echo "====== 构建完成 ======"
echo "产物目录: $SCRIPT_DIR/$BUILD_DIR"
