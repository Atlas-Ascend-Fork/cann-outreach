#!/bin/bash
# build.sh — gcd123 算子构建入口
# 用法：bash build.sh            # 编译 Host 侧与 Kernel 侧
#       bash build.sh clean      # 清理构建产物
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"

if [ "$1" = "clean" ]; then
    rm -rf "${BUILD_DIR}"
    echo "已清理构建目录：${BUILD_DIR}"
    exit 0
fi

# 加载 CANN 环境变量（若尚未设置）
if [ -z "${ASCEND_HOME_PATH}" ] && [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "错误：未检测到 CANN Toolkit，请先执行 source <cann安装目录>/set_env.sh"
    exit 1
fi

echo "使用 CANN Toolkit：${ASCEND_HOME_PATH}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo ""
echo "构建完成，产物位于：${BUILD_DIR}"
echo "  - Host 侧算子库：${BUILD_DIR}/libgcd123_host.so"
echo "  - Kernel 侧目标：${BUILD_DIR}/gcd123.o"
