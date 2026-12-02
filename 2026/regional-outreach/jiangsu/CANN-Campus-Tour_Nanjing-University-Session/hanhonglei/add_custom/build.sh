#!/bin/bash
# ==============================================================================
# add_custom 算子构建入口
# 用法: ./build.sh <目标型号> (可选, 默认 Ascend910B1)
# 示例: ./build.sh Ascend910B1
#       ./build.sh Ascend910
#       ./build.sh Ascend310P3
# 构建产物输出到 build_out/ 目录, 包含生成的自定义算子包
# ==============================================================================

set -e

# 仅清空本工程的构建产物, 不影响其他内容
BUILD_OUT_DIR="$(dirname "$(realpath "$0")")/build_out"
if [ -d "${BUILD_OUT_DIR}" ]; then
    rm -rf "${BUILD_OUT_DIR}"
fi
mkdir -p "${BUILD_OUT_DIR}"

# CANN 安装路径
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    export ASCEND_HOME_PATH
fi

if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] CANN toolkit not found at ${ASCEND_HOME_PATH}"
    echo "        please install CANN and set ASCEND_HOME_PATH"
    exit 1
fi

# 目标型号
TARGET_SOC=$(echo "$1" | tr 'A-Z' 'a-z')

echo "[INFO] CANN_HOME  = ${ASCEND_HOME_PATH}"
echo "[INFO] TARGET_SOC = ${TARGET_SOC:-default}"
echo "[INFO] BUILD_OUT  = ${BUILD_OUT_DIR}"

# 生成算子包
bash ./scripts/gen_build_and_install.sh "${TARGET_SOC}" "${BUILD_OUT_DIR}"

echo "[INFO] Build finished, output in ${BUILD_OUT_DIR}"
