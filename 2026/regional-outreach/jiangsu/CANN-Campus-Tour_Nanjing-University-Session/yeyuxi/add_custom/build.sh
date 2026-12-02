#!/bin/bash
# 构建入口：编译 Host 侧动态库与 Kernel 侧二进制
# 用法: bash build.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 1. 定位 CANN 包路径
if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
echo "Using CANN path: $ASCEND_HOME_PATH"

# 2. 加载 CANN 环境变量（设置编译器与运行库路径）
if [ -f "$ASCEND_HOME_PATH/bin/setenv.bash" ]; then
    source "$ASCEND_HOME_PATH/bin/setenv.bash"
fi

# 3. CMake 编译（Host 侧动态库 + Kernel 侧目标）
mkdir -p build_out
cd build_out
cmake ..
make -j8

echo "Build finished. Output: $SCRIPT_DIR/build_out"
