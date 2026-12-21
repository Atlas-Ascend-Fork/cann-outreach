#!/bin/bash
# =============================================================================
# add_custom 算子构建脚本
# 用法：./build.sh [build_type]
#   build_type: Debug | Release (默认 Release)
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_TYPE=${1:-Release}
BUILD_DIR="${SCRIPT_DIR}/build"

echo "=========================================="
echo " add_custom 算子构建"
echo " 类型: ${BUILD_TYPE}"
echo " 目录: ${BUILD_DIR}"
echo "=========================================="

# 1. 检查 CANN 环境
if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "[WARN] ASCEND_TOOLKIT_HOME 未设置，使用默认路径 /usr/local/Ascend/ascend-toolkit/latest"
    export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
fi

echo "[INFO] ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}"

# 2. 创建构建目录
mkdir -p "${BUILD_DIR}"

# 3. 使用 msopst 编译 Kernel（Ascend C 专用编译器）
if command -v msopst &>/dev/null; then
    echo "[INFO] 使用 msopst 编译 Kernel..."
    msopst --ascendc \
        --output "${BUILD_DIR}" \
        "${SCRIPT_DIR}/op_kernel/add_custom_kernel.cpp"
    echo "[INFO] Kernel 编译完成"
else
    echo "[WARN] msopst 未找到，跳过 Kernel 编译（请在 CANN 开发环境中运行）"
fi

# 4. 使用 CMake 编译 Host 侧
echo "[INFO] 使用 CMake 编译 Host..."
cd "${BUILD_DIR}"
cmake3 "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_INSTALL_PREFIX="${BUILD_DIR}/install"

make -j$(nproc 2>/dev/null || echo 4)
echo "[INFO] Host 编译完成"

# 5. 打包算子产物
echo "[INFO] 打包算子产物..."
if [ -f "${BUILD_DIR}/add_custom_host.so" ]; then
    cp "${BUILD_DIR}/add_custom_host.so" "${BUILD_DIR}/add_custom_op.so"
    echo "[INFO] 算子产物: ${BUILD_DIR}/add_custom_op.so"
fi

echo "=========================================="
echo " 构建完成"
echo "=========================================="