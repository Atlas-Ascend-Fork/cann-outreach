#!/bin/bash
# ============================================================
# add_custom 算子构建入口脚本
#
# 用法：
#   ./build.sh                      # 默认 CANN 路径 /usr/local/Ascend/ascend-toolkit/latest
#   ./build.sh /path/to/cann        # 指定 CANN 安装路径
# ============================================================
set -e

CANN_PATH=${1:-/usr/local/Ascend/ascend-toolkit/latest}

if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] CANN 路径不存在: ${CANN_PATH}"
    echo "        请传入实际的 CANN 工具包安装路径，例如: ./build.sh /usr/local/Ascend/ascend-toolkit/latest"
    exit 1
fi

BUILD_DIR=build
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"

mkdir -p "${BUILD_DIR}"

echo "[INFO] 配置 CMake，CANN 路径: ${CANN_PATH}"
cmake -B "${BUILD_DIR}" \
      -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
      -DCMAKE_BUILD_TYPE=Release

echo "[INFO] 开始编译 Host 侧算子库..."
cmake --build "${BUILD_DIR}" -j8

echo "[INFO] 构建完成，产物位于 ${SCRIPT_DIR}/${BUILD_DIR}/"
