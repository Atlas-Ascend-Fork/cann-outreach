#!/bin/bash

# GCD123 算子构建脚本

set -e

echo "开始构建 GCD123 算子..."

# 检查 CANN 环境
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "警告: ASCEND_HOME_PATH 未设置，使用默认路径 /usr/local/Ascend/ascend-toolkit/latest"
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

# 创建构建目录
mkdir -p build
cd build

# 运行 CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# 编译
make -j$(nproc)

echo "构建完成！"