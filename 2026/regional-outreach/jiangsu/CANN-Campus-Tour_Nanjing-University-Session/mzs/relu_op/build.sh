#!/bin/bash
# relu 算子构建脚本
# 用法: ./build.sh [build_type]
# 默认 build_type 为 Release

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_TYPE="${1:-Release}"
BUILD_DIR="${SCRIPT_DIR}/build"
INSTALL_DIR="${SCRIPT_DIR}/output"

echo "========================================"
echo "Building relu operator"
echo "Build type: ${BUILD_TYPE}"
echo "Build dir: ${BUILD_DIR}"
echo "Install dir: ${INSTALL_DIR}"
echo "========================================"

# 检查 ASCEND_TOOLKIT_BASE 环境变量
if [ -z "${ASCEND_TOOLKIT_BASE}" ]; then
    echo "Error: ASCEND_TOOLKIT_BASE not set"
    echo "Please set ASCEND_TOOLKIT_BASE to your CANN toolkit path"
    exit 1
fi

# 创建构建目录
mkdir -p "${BUILD_DIR}"
mkdir -p "${INSTALL_DIR}"

# 进入构建目录
cd "${BUILD_DIR}"

# 运行 CMake
cmake3 -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
    "${SCRIPT_DIR}"

# 编译
make -j$(nproc)

# 安装
make install

echo "========================================"
echo "Build completed successfully!"
echo "Output: ${INSTALL_DIR}"
echo "========================================"