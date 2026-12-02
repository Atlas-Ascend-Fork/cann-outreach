#!/bin/bash
# ============================================================================
# add_custom 算子构建入口
#
# 用法:
#   bash build.sh [SOC_VERSION]
# 示例:
#   bash build.sh ascend910b4
#
# 环境要求:
#   已安装 CANN Toolkit（默认 /usr/local/Ascend/ascend-toolkit/latest），
#   或已导出 ASCEND_HOME_PATH 环境变量。
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# CANN 安装路径
if [ -n "${ASCEND_HOME_PATH}" ]; then
    CANN_PATH="${ASCEND_HOME_PATH}"
elif [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    CANN_PATH=/usr/local/Ascend/ascend-toolkit/latest
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
    echo "[ERROR] 未找到 CANN Toolkit，请先 source set_env.sh 或设置 ASCEND_HOME_PATH"
    exit 1
fi

# 目标 SoC 型号（第一个参数，可选）
SOC_VERSION="${1:-ascend910b4}"

echo "[INFO] CANN_PATH   = ${CANN_PATH}"
echo "[INFO] SOC_VERSION = ${SOC_VERSION}"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake .. -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" -DSOC_VERSION="${SOC_VERSION}"
make -j$(nproc)

echo "[INFO] 构建完成："
echo "  - Host 侧动态库 : ${BUILD_DIR}/libcust_ops.so"
echo "  - Kernel 侧目标 : ${BUILD_DIR}/kernels/"
