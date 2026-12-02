#!/usr/bin/env bash
# 清理Relu算子工程构建产物（不影响源码）
set -euo pipefail
cd "$(dirname "$0")/.."

echo "清理构建产物: build/ test/build/ test/output/"
rm -rf build test/build test/output
echo "清理完成。"
