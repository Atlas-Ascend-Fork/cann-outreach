#!/bin/bash
# ==============================================================================
# add_custom 算子构建入口
# 用法: bash build.sh [SOC_VERSION]
# 示例: bash build.sh Ascend910B1
# ==============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"
OUT_DIR="${SCRIPT_DIR}/build_out"

# 默认目标芯片型号，可按需改为 Ascend310B1 等
SOC_VERSION=${1:-"Ascend910B1"}

echo "[INFO] 开始构建 add_custom，SOC_VERSION=${SOC_VERSION}"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake -DSOC_VERSION=${SOC_VERSION} ..
make -j$(nproc)

# 收集构建产物
mkdir -p "${OUT_DIR}"
cp -f "${BUILD_DIR}"/*.so "${OUT_DIR}/" 2>/dev/null || true

echo "[INFO] 构建完成，产物位于 ${OUT_DIR}"
