#!/usr/bin/env bash
# =============================================================================
# clean.sh — 清理 add_custom 工程构建产物
#
# 仅删除 build/ 目录（CMake 构建产物），不影响源码与交付内容。
#
# 用法： bash scripts/clean.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${PROJECT_ROOT}/build"

if [[ -d "${BUILD_DIR}" ]]; then
    echo "[clean.sh] 删除构建目录: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
else
    echo "[clean.sh] 无构建目录，无需清理。"
fi

echo "[clean.sh] 清理完成。"
