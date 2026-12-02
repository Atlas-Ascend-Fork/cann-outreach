#!/usr/bin/env bash
# 清理构建产物
set -e
cd "$(dirname "$0")/.."
rm -rf build
echo "清理完成"
