#!/usr/bin/env bash
# Gcd123 算子构建脚本
# 前置条件：已安装 CANN 并执行 source <CANN安装目录>/set_env.sh
set -euo pipefail

: "${ASCEND_HOME_PATH:?未设置 ASCEND_HOME_PATH，请先执行: source <CANN安装目录>/set_env.sh}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}"

make -j"$(nproc 2>/dev/null || echo 4)"

echo "构建完成，产物位于 ${BUILD_DIR}/"
echo "  - gcd123.o          (AscendC 内核)"
echo "  - libgcd123_op_host (宿主侧推导库)"
echo "下一步：bash scripts/package.sh 组装自定义算子包"
