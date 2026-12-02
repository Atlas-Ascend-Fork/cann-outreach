#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh [-v <soc_version>]   例如: bash build.sh -v ascend910b
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR=${SCRIPT_DIR}/build
SOC_VERSION="ascend910b"

while getopts "v:" opt; do
    case ${opt} in
        v) SOC_VERSION=${OPTARG} ;;
        *) echo "Usage: bash build.sh [-v <soc_version>]"; exit 1 ;;
    esac
done

# CANN 软件包路径，可用环境变量 CANN_PATH 覆盖
CANN_PATH=${CANN_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
if [ -f "${CANN_PATH}/set_env.sh" ]; then
    source "${CANN_PATH}/set_env.sh"
fi

echo "[add_custom] CANN path : ${CANN_PATH}"
echo "[add_custom] soc series: ${SOC_VERSION}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
    -DASCEND_SOC_SERIES="${SOC_VERSION}"
cmake --build "${BUILD_DIR}" --target binary package --parallel "$(nproc)"

echo "[add_custom] Build finished. Output is in ${BUILD_DIR}."
