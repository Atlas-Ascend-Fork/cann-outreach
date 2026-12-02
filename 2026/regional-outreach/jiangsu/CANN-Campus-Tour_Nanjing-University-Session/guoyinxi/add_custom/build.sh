#!/bin/bash
# add_custom 算子构建入口脚本
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# 1. 定位 CANN 软件包路径
if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    elif [ -d /home/HwHiAiUser/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=/home/HwHiAiUser/Ascend/ascend-toolkit/latest
    else
        echo "ERROR: CANN toolkit not found, please export ASCEND_HOME_PATH first." >&2
        exit 1
    fi
fi

# 2. 加载 CANN 环境变量
if [ -f "$ASCEND_HOME_PATH/bin/setenv.bash" ]; then
    source "$ASCEND_HOME_PATH/bin/setenv.bash"
fi

# 3. CMake 构建 Host 侧动态库
BUILD_DIR="$SCRIPT_DIR/build"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
cmake -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" ..
make -j$(nproc)

echo "========================================"
echo "build success! output: $BUILD_DIR/libadd_custom.so"
