#!/bin/bash
# Gcd123 自定义算子构建入口。
#
# 前置条件（装有 CANN 工具链的 Linux 机器）:
#   export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
#   source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash
#
# 用法:
#   ./build.sh [soc_version]          # 例如 ./build.sh ascend910b4（默认 ascend910b4）
#
# 产物:
#   build_out/custom_opp_<soc>_<os>_<arch>.run  -- 用其安装算子包:
#   ./build_out/custom_opp_*.run
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"
SOC_VERSION="${1:-ascend910b4}"

if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "ERROR: ASCEND_TOOLKIT_HOME 未设置，请先 source CANN 的 setenv.bash。" >&2
    exit 1
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_PATH="${ASCEND_TOOLKIT_HOME}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DCMAKE_SKIP_RPATH=TRUE

make -j"$(nproc)" binary package

echo ""
echo "构建完成。算子包："
ls -1 "${BUILD_DIR}"/custom_opp_*.run 2>/dev/null || echo "（未找到 custom_opp_*.run，请检查构建日志）"
echo "安装：./build_out/custom_opp_*.run"
