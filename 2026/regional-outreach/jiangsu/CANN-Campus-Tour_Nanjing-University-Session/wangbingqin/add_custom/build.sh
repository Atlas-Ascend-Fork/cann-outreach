#!/bin/bash
# add_custom 算子构建入口脚本
# 用法: bash build.sh [目标AI处理器系列，默认 ascend910b]
set -e

SOC_SERIES="${1:-ascend910b}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# 1. 检测并加载 CANN 环境变量
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    elif [ -d "/usr/local/Ascend/cann" ]; then
        export ASCEND_HOME_PATH="/usr/local/Ascend/cann"
    else
        echo "[ERROR] 未检测到 ASCEND_HOME_PATH，请先 source CANN 环境变量脚本（如 set_env.sh）。"
        exit 1
    fi
fi

if [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/set_env.sh"
elif [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/bin/setenv.bash"
fi

echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "[INFO] ASCEND_SOC_SERIES = ${SOC_SERIES}"

# 2. CMake 配置与并行编译
BUILD_DIR="${SCRIPT_DIR}/build_out"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_SOC_SERIES="${SOC_SERIES}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -Dvendor_name=customize

JOBS="$(nproc 2>/dev/null || echo 8)"
cmake --build "${BUILD_DIR}" --target binary package --parallel "${JOBS}"

echo "[INFO] 构建完成，算子安装包已生成于 ${BUILD_DIR}/ 目录。"
