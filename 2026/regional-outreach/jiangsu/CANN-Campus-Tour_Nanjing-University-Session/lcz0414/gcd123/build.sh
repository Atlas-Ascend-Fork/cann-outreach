#!/usr/bin/env bash
# =============================================================================
# Gcd123 自定义算子构建入口
#
# 前置条件（装有 CANN toolkit 的 Linux 机器，如 Atlas A2）：
#   export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
#   source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash
#
# 用法：
#   bash build.sh [soc_version]      # 缺省 ascend910b4，按实际芯片型号替换
#
# 产物：
#   build_out/custom_opp_<soc>_<os>_<arch>.run
#   安装：./build_out/custom_opp_*.run
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"
SOC_VERSION="${1:-ascend910b4}"

if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "ERROR: ASCEND_TOOLKIT_HOME 未设置，请先 source CANN 的 setenv.bash。"
    exit 1
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DCMAKE_SKIP_RPATH=TRUE

make -j"$(nproc)" binary package

echo ""
echo "构建完成，算子安装包："
ls -1 "${BUILD_DIR}"/custom_opp_*.run
echo "执行 ./build_out/custom_opp_*.run 完成安装。"
