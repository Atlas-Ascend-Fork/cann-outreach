#!/bin/bash
#
# gcd123 工程清理脚本：删除编译产物（build 目录与 test 输出）
#
# 用法: bash scripts/clean.sh
#
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

rm -rf "${ROOT_DIR}/build"
rm -rf "${ROOT_DIR}/test/build" "${ROOT_DIR}/test/output"

echo "已清理: build/  test/build/  test/output/"
