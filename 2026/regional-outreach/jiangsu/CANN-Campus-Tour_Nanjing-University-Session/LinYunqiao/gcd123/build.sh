#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# gcd123 自定义算子构建入口
#
# 用法:
#   bash build.sh <soc_version>
# 示例:
#   bash build.sh ascend910b
#
# 构建成功后产物输出至 build/:
#   build/op_host/libgcd123.so    算子注册库
#   build/op_kernel/gcd123.o      kernel 目标文件
#   build/package/                可安装的自定义算子包

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
SOC_VERSION=${1:-${SOC_VERSION:-ascend910b}}
BUILD_DIR=${SCRIPT_DIR}/build

echo "======================================================"
echo " gcd123 自定义算子构建"
echo "   soc_version : ${SOC_VERSION}"
echo "   工程目录    : ${SCRIPT_DIR}"
echo "======================================================"

# ---------- 1. 检查并加载 CANN 环境 ----------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        echo "[INFO] 未检测到 ASCEND_HOME_PATH，自动加载默认 CANN 环境"
        # shellcheck disable=SC1091
        source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
    else
        echo "[ERROR] 未检测到 CANN 环境，请先执行:"
        echo "        source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh"
        exit 1
    fi
fi
echo "[INFO] CANN 路径: ${ASCEND_HOME_PATH}"

# ---------- 2. 配置并编译 ----------
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION="${SOC_VERSION}"
cmake --build "${BUILD_DIR}" --target package -- -j"$(nproc)"

echo "======================================================"
echo " 构建成功!"
echo "   安装包: ${BUILD_DIR}/package"
echo " 后续步骤:"
echo "   1) 安装算子: bash ${SCRIPT_DIR}/scripts/install_custom.sh ${SOC_VERSION}"
echo "   2) 功能验证: python3 ${SCRIPT_DIR}/scripts/test_gcd123.py"
echo "======================================================"
