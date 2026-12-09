#!/bin/bash
# ReluCustom 算子工程编译脚本
# 用法: bash build.sh --soc=ascend910b
# 说明: 需先执行 source /usr/local/Ascend/ascend-toolkit/set_env.sh 配置 CANN 环境

set -e

SOC="ascend910b"
for arg in "$@"; do
    case "${arg}" in
        --soc=*) SOC="${arg#--soc=}" ;;
    esac
done

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未设置 ASCEND_HOME_PATH，请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PACKAGE_PATH}" \
    -DASCEND_SOC_SERIES="${SOC}" \
    -Dvendor_name=customize \
    "${SCRIPT_DIR}"

make -j"$(nproc)"

echo "[OK] 编译完成，算子安装包（custom_opp_*.run）位于 ${BUILD_DIR}，直接执行即可部署。"
