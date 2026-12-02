#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh
# 依赖: 已安装 CANN Toolkit（已 source set_env.sh / CANN_TOOLKIT_ROOT 已配置）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_DIR="${SCRIPT_DIR}/out"

if [ -z "${CANN_TOOLKIT_ROOT}" ] && [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未检测到 CANN 环境，请先 source ${ASCEND_HOME}/set_env.sh 或 CANN Toolkit 中的 set_env.sh"
    exit 1
fi

echo "==> CANN_TOOLKIT_ROOT=${CANN_TOOLKIT_ROOT}"
echo "==> ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"

echo "==> 配置 CMake ..."
cmake -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -S "${SCRIPT_DIR}"

echo "==> 编译算子 ..."
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "==> 构建完成，产物目录: ${OUTPUT_DIR}"
