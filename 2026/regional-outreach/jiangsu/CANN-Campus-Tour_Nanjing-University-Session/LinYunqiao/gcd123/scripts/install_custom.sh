#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# gcd123 自定义算子安装脚本
#
# 用法:
#   bash scripts/install_custom.sh <soc_version>
# 示例:
#   bash scripts/install_custom.sh ascend910b
#
# 前置条件: 已成功执行 bash build.sh <soc_version>

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
SOC_VERSION=${1:-${SOC_VERSION:-ascend910b}}
PACKAGE_DIR=${PROJECT_DIR}/build/package

# ---------- 1. 检查 CANN 环境 ----------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        # shellcheck disable=SC1091
        source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
    else
        echo "[ERROR] 未检测到 CANN 环境，请先执行: source set_env.sh"
        exit 1
    fi
fi

# ---------- 2. 检查构建产物 ----------
for f in "${PACKAGE_DIR}/op_host/libgcd123.so" "${PACKAGE_DIR}/op_kernel/gcd123.o"; do
    if [ ! -f "$f" ]; then
        echo "[ERROR] 缺少产物 ${f}，请先执行: bash build.sh ${SOC_VERSION}"
        exit 1
    fi
done

# ---------- 3. 安装到 CANN Toolkit 自定义算子目录 ----------
OPP_DIR=${ASCEND_HOME_PATH}/opp
OP_INSTALL_DIR=${OPP_DIR}/package/gcd123_${SOC_VERSION}

echo "[INFO] 安装 gcd123 -> ${OP_INSTALL_DIR}"
mkdir -p "${OP_INSTALL_DIR}/op_host" "${OP_INSTALL_DIR}/op_kernel"
cp -f "${PACKAGE_DIR}/op_host/libgcd123.so" "${OP_INSTALL_DIR}/op_host/"
cp -f "${PACKAGE_DIR}/op_kernel/gcd123.o" "${OP_INSTALL_DIR}/op_kernel/"

echo "[INFO] 安装完成。"
echo "后续验证:"
echo "  export CUSTOM_OP_PATH=${OP_INSTALL_DIR}"
echo "  python3 ${SCRIPT_DIR}/test_gcd123.py --N4 2 --N3 3 --N2 4 --N1 5"
