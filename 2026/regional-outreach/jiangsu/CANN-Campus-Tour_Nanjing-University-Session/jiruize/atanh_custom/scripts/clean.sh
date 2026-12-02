#!/usr/bin/env bash
# ============================================================
# 清理构建产物
# 用法: ./scripts/clean.sh
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${PROJECT_DIR}/build"

if [ -d "${BUILD_DIR}" ]; then
    rm -rf "${BUILD_DIR}"
    echo "[clean] 已删除 ${BUILD_DIR}"
else
    echo "[clean] 无需清理"
fi
