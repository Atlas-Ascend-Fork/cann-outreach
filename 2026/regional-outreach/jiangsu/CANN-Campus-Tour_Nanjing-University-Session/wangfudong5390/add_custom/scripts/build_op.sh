#!/usr/bin/env bash
# 一键构建 AddCustom 算子（Host + Kernel）
# 用法: bash scripts/build_op.sh [BUILD_DIR]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${PROJECT_DIR}/build}"

# 加载环境变量
source "${SCRIPT_DIR}/setup_env.sh"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
      -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES}" \
      "${PROJECT_DIR}"

make -j"$(nproc)"

echo "[INFO] 构建完成，产物位于: ${BUILD_DIR}"
