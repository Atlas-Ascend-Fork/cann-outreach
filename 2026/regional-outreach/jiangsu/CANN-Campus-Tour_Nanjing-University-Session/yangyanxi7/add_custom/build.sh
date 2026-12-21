#!/bin/bash
# AddCustom 算子构建脚本
# 使用方式: ./build.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
INSTALL_DIR="${SCRIPT_DIR}/out"

echo "========================================"
echo "Building AddCustom operator..."
echo "========================================"

# 创建构建目录
mkdir -p "${BUILD_DIR}"
mkdir -p "${INSTALL_DIR}"

# 进入构建目录
cd "${BUILD_DIR}"

# 配置 CMake
cmake -DCMAKE_BUILD_TYPE=Release ..

# 编译
make -j$(nproc)

# 安装
make install

echo "========================================"
echo "Build completed!"
echo "Output directory: ${INSTALL_DIR}"
echo "========================================"