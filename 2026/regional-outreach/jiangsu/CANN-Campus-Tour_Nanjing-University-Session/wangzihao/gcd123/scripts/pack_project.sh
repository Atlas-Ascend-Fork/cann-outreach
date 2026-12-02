#!/bin/bash
# gcd123 算子整包打包脚本（可选）
# 将工程目录打包为不含编译产物、缓存的干净压缩包，用于交付或提交。

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT_DIR="${1:-$(dirname "$PROJECT_ROOT")}"
OUTPUT_FILE="${OUTPUT_DIR}/gcd123.tar.gz"

tar -czf "$OUTPUT_FILE" -C "$PROJECT_ROOT" \
    --exclude='.git' \
    --exclude='.gitignore' \
    --exclude='.gitattributes' \
    --exclude='.gitmodules' \
    --exclude='.gitkeep' \
    --exclude='__pycache__' \
    --exclude='*.log' \
    --exclude='build' \
    --exclude='*.bin' \
    op_host op_kernel scripts build.sh CMakeLists.txt README.md

echo "打包完成: ${OUTPUT_FILE}"
