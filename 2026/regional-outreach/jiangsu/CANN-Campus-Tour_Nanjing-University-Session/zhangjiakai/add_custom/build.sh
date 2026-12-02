#!/bin/bash
# ==============================================================================
# build.sh — add_custom 算子工程构建入口
#
# 用法：
#   bash build.sh                          # 默认 SOC_VERSION=Ascend910B1
#   bash build.sh ascend910                # 指定芯片型号（ascend910/ascend310p/ascend910b 等）
#
# 环境要求：
#   - 已安装 CANN Toolkit（默认路径 /usr/local/Ascend/ascend-toolkit/latest）
#   - 或通过环境变量 ASCEND_CANN_PACKAGE_PATH 指定 CANN 安装路径
# ==============================================================================
set -e

cur_dir=$(cd "$(dirname "$0")" && pwd)

# CANN 软件包路径
if [ -z "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    fi
    ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
fi
export ASCEND_CANN_PACKAGE_PATH

# 芯片型号
SOC_VERSION=${1:-Ascend910B1}
echo "[build.sh] ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}"
echo "[build.sh] SOC_VERSION              = ${SOC_VERSION}"

# 清理并创建构建目录
build_dir=${cur_dir}/build
rm -rf "${build_dir}"
mkdir -p "${build_dir}"
cd "${build_dir}"

cmake .. \
    -DASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} \
    -DSOC_VERSION=${SOC_VERSION}

make -j$(nproc)

echo ""
echo "[build.sh] Build finished. Artifacts in: ${build_dir}"
