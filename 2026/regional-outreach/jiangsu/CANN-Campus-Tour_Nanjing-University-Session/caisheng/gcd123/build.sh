#!/bin/bash
# gcd123 自定义算子构建入口。
#
# 前置条件 (装有 CANN toolkit 的 Linux 环境):
#   export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
#   source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash
#
# 用法:
#   bash build.sh <soc_version>      # 如 bash build.sh ascend910b4
#
# 产物:
#   build_out/package_out/custom_opp_<os>_<arch>.tar.gz
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"
SOC_VERSION="${1:-ascend910b4}"

if [ -z "${ASCEND_TOOLKIT_HOME}" ] && [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "ERROR: ASCEND_TOOLKIT_HOME is not set. Source CANN setenv.bash first."
    exit 1
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_COMPUTE_UNIT="${SOC_VERSION}" \
    -DCMAKE_SKIP_RPATH=TRUE

cmake --build . -j"$(nproc)"
cmake --build . --target package

echo ""
echo "Build finished. Package:"
ls -1 "${BUILD_DIR}"/package_out/custom_opp_*.tar.gz
