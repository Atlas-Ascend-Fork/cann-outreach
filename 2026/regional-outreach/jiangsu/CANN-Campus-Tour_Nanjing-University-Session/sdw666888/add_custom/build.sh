#!/bin/bash
# ***************************************************************************
# build.sh — add_custom 算子工程构建入口
#
# 用法：
#   ./build.sh [SOC_VERSION]
#   SOC_VERSION 可选值如 Ascend910B1、Ascend910、Ascend310P 等，
#   默认为 Ascend910B1，也可通过环境变量 SOC_VERSION 传入。
#
# 产物输出到 build/output/ 目录。
# ***************************************************************************
set -e

# CANN 环境变量（按实际安装路径调整）
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

# SoC 型号，默认 Ascend910B1
export SOC_VERSION=${SOC_VERSION:-Ascend910B1}

BUILD_DIR=build
OUTPUT_DIR=${BUILD_DIR}/output

echo "[INFO] SOC_VERSION = ${SOC_VERSION}"

# 配置并编译
cmake -B ${BUILD_DIR} -DCMAKE_BUILD_TYPE=Release
cmake --build ${BUILD_DIR} -j$(nproc)

mkdir -p ${OUTPUT_DIR}
cp -f ${BUILD_DIR}/*.so ${OUTPUT_DIR}/ 2>/dev/null || true
cp -f ${BUILD_DIR}/*.o  ${OUTPUT_DIR}/ 2>/dev/null || true

echo "[INFO] 构建完成，产物位于 $(pwd)/${OUTPUT_DIR}"
