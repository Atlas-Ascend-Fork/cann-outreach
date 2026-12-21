#!/bin/bash
# ==============================================================================
# build.sh - add_custom 算子一键构建脚本
# 用法：./build.sh
# ==============================================================================
set -e

# ---- 环境检查 ----
if [ -z "$ASCEND_TOOLKIT_HOME" ] && [ -z "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] 未检测到 CANN 环境变量，请先执行："
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "[INFO] 构建目录: ${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# ---- CMake 配置 ----
echo "[INFO] 运行 CMake 配置..."
cmake "${SCRIPT_DIR}" \
    -DAscend_Cann_DIR="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH}}" \
    -DCMAKE_BUILD_TYPE=Release
if [ $? -ne 0 ]; then
    echo "[ERROR] CMake 配置失败"
    exit 1
fi

# ---- 编译 ----
NPROC=$(nproc 2>/dev/null || echo 4)
echo "[INFO] 使用 ${NPROC} 线程编译..."
make -j"${NPROC}"
if [ $? -ne 0 ]; then
    echo "[ERROR] 编译失败"
    exit 1
fi

echo "[INFO] 构建完成。"
echo "[INFO] 算子包位于: ${BUILD_DIR}/AddCustom_op_kernel.so"