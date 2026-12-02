#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh [-v SOC_VERSION] [-i CANN安装路径]
# 默认 SOC_VERSION=ascend910b，默认 CANN 路径 /usr/local/Ascend/ascend-toolkit/latest
set -e

SOC_VERSION_DEFAULT="ascend910b"
CANN_PATH_DEFAULT="/usr/local/Ascend/ascend-toolkit/latest"

SOC_VERSION="${SOC_VERSION:-${SOC_VERSION_DEFAULT}}"
ASCEND_HOME="${ASCEND_HOME:-${CANN_PATH_DEFAULT}}"

while getopts "v:i:" opt; do
    case ${opt} in
        v) SOC_VERSION=${OPTARG} ;;
        i) ASCEND_HOME=${OPTARG} ;;
        *) echo "用法: bash build.sh [-v SOC_VERSION] [-i CANN安装路径]" && exit 1 ;;
    esac
done

cd "$(dirname "$0")"

# 使能 CANN 环境变量
if [ -f "${ASCEND_HOME}/bin/setenv.bash" ]; then
    source "${ASCEND_HOME}/bin/setenv.bash"
fi
export ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME}}

BUILD_DIR=build
rm -rf ${BUILD_DIR}
mkdir -p ${BUILD_DIR}

echo "[add_custom] SOC_VERSION = ${SOC_VERSION}"
echo "[add_custom] CANN_PATH   = ${ASCEND_HOME}"

cmake -B ${BUILD_DIR} \
    -DASCEND_COMPUTE_UNIT=${SOC_VERSION} \
    -Dvendor_name=add_custom \
    -DCMAKE_BUILD_TYPE=Release

cmake --build ${BUILD_DIR} -j$(nproc)

echo "[add_custom] 构建完成，算子包输出目录: ${BUILD_DIR}/"
