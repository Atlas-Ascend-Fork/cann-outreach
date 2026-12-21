#!/bin/bash

# AscendC Relu 算子构建脚本
# 使用方法: ./build.sh

set -e

# 脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== AscendC Relu 算子构建开始 ==="
echo "工作目录: $SCRIPT_DIR"

# 清理旧的构建产物
echo "清理构建目录..."
rm -rf build
mkdir -p build

# 进入构建目录
cd build

# 运行 CMake 配置
echo "配置 CMake..."
cmake ..

# 编译
echo "开始编译..."
cmake --build . -j$(nproc)

# 返回上级目录
cd ..

echo "=== 构建完成 ==="