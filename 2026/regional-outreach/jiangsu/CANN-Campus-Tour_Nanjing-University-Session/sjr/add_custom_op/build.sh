#!/bin/bash
# add_custom 算子构建脚本
# 用法: ./build.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "========================================"
echo "  add_custom 算子构建"
echo "========================================"

# 检查 CANN 环境
if [ -z "${ASCEND_HOME}" ]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_HOME="/usr/local/Ascend/ascend-toolkit/latest"
    else
        echo "错误: 未找到 CANN 安装路径"
        echo "请设置环境变量 ASCEND_HOME 指向 CANN Toolkit 安装目录"
        echo "例如: export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest"
        exit 1
    fi
fi

echo "ASCEND_HOME: ${ASCEND_HOME}"

# 检查 Ascend C 编译器
if [ ! -f "${ASCEND_HOME}/compiler/ccec_compiler/bin/ccec" ]; then
    echo "警告: 未找到 Ascend C 编译器，请确认 CANN 安装完整"
fi

# 创建构建目录
mkdir -p "${BUILD_DIR}"

# 执行 CMake 配置
echo "正在配置构建..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_HOME="${ASCEND_HOME}" \
    -DCMAKE_BUILD_TYPE=Release

# 执行编译
echo "正在编译..."
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "========================================"
echo "  构建完成"
echo "  产物目录: ${BUILD_DIR}"
echo "========================================"