#!/bin/bash
# =============================================================================
# install.sh
# 将构建产物打包为 .so 算子包并安装到 CANN 的自定义算子（opp）目录。
#
# 用法：
#   bash scripts/install.sh
#
# 前提：
#   1. 已完成 build.sh 构建，build/ 下存在 Host 库与 Kernel 目标文件。
#   2. 已设置 CANN_PACKAGE_PATH / ASCEND_TOOLKIT_HOME 环境变量。
# =============================================================================

set -e

# 进入工程根目录
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT_DIR}"

BUILD_DIR="${ROOT_DIR}/build"

# 检查构建产物
if [ ! -d "${BUILD_DIR}" ]; then
    echo "[ERROR] 未找到构建目录 ${BUILD_DIR}，请先执行 ./build.sh"
    exit 1
fi

# 检查 CANN 环境
if [ -z "${CANN_PACKAGE_PATH}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "[ERROR] 未设置 CANN_PACKAGE_PATH 或 ASCEND_TOOLKIT_HOME"
    exit 1
fi

# 自定义算子安装目录（opp 包目录，可按实际环境调整）
OPP_PKG_PATH="${ASCEND_TOOLKIT_HOME:-${CANN_PACKAGE_PATH}}/opp"
CUSTOM_OPP_DIR="${OPP_PKG_PATH}/custom/add_custom"
mkdir -p "${CUSTOM_OPP_DIR}/kernel" "${CUSTOM_OPP_DIR}/op_host" "${CUSTOM_OPP_DIR}/op_api"

# 复制 Host 库（.so）
HOST_SO="$(find "${BUILD_DIR}" -name 'libadd_custom*.so' | head -n 1)"
if [ -n "${HOST_SO}" ]; then
    cp -f "${HOST_SO}" "${CUSTOM_OPP_DIR}/op_host/"
    echo "[INFO] 已安装 Host 库: ${HOST_SO}"
fi

# 复制 Kernel 目标文件（.o）
KERNEL_OBJ="$(find "${BUILD_DIR}" -name 'add_custom*.o' | head -n 1)"
if [ -n "${KERNEL_OBJ}" ]; then
    cp -f "${KERNEL_OBJ}" "${CUSTOM_OPP_DIR}/kernel/"
    echo "[INFO] 已安装 Kernel 目标文件: ${KERNEL_OBJ}"
fi

echo "[INFO] 算子包已安装到: ${CUSTOM_OPP_DIR}"
echo "[INFO] 提示：如使用自研算子包，需在运行时通过 ASCEND_CUSTOM_OPP_PATH 指定该目录"
