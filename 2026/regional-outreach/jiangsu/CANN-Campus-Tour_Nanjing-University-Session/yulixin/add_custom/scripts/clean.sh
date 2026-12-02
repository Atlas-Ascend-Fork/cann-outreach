#!/usr/bin/env bash
#===============================================================================
# add_custom 算子 —— 清理构建产物（不删除源码）
# 用法：bash scripts/clean.sh
#===============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

rm -rf "${ROOT_DIR}/build"
rm -rf "${ROOT_DIR}/scripts/build"

echo "清理完成: build/, scripts/build/"
