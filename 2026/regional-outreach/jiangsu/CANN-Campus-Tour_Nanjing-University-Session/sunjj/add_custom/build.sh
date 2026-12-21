#!/bin/bash
# add_custom 算子构建脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "=== 构建 add_custom 算子 ==="
echo "工程目录: ${SCRIPT_DIR}"
echo "构建目录: ${BUILD_DIR}"

# 检查 Ascend 环境变量
if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "错误: 未设置 ASCEND_TOOLKIT_HOME 环境变量"
    echo "请执行: export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest"
    exit 1
fi

echo "Ascend Toolkit: ${ASCEND_TOOLKIT_HOME}"

# 创建构建目录
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# CMake 配置
echo "正在配置 CMake..."
cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release

# 编译
echo "正在编译..."
make -j$(nproc)

echo ""
echo "=== 构建完成 ==="
echo "输出目录: ${BUILD_DIR}"