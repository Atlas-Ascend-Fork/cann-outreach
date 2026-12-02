#!/usr/bin/env bash
# =============================================================================
# build.sh — add_custom 算子构建入口
#
# 用法：
#   ./build.sh
#
# 可选环境变量：
#   ASCEND_SOC_SERIES   构建目标（AI 处理器系列），默认 Ascend910B3
#                       注意：需与 op_host/add_custom.cpp 中 .AddConfig(...) 保持一致
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

SOC_SERIES="${ASCEND_SOC_SERIES:-Ascend910B3}"
BUILD_DIR="build"

echo ">>> [1/2] CMake 配置（目标：${SOC_SERIES}）"
cmake -S . -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_SERIES}"

echo ">>> [2/2] CMake 构建（binary + package）"
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo ">>> 构建完成，算子安装包（.run）位于 ${BUILD_DIR}/ 目录。"
ls -1 "${BUILD_DIR}"/*.run 2>/dev/null || true
