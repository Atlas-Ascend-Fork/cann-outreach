#!/usr/bin/env bash
# ============================================================================
# atanh 算子工程 —— 清理脚本
#
# 删除构建产物（build/ 目录），使交付目录恢复为纯源码状态。
# 用法：bash scripts/clean.sh
# ============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -d "${PROJECT_ROOT}/build" ]; then
    rm -rf "${PROJECT_ROOT}/build"
    echo "Removed ${PROJECT_ROOT}/build"
else
    echo "Nothing to clean (no build/ directory found)."
fi
