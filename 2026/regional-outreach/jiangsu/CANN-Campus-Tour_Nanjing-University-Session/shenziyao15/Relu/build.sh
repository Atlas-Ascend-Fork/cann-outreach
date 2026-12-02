#!/bin/bash
# Relu 算子构建入口
# 用法：bash build.sh [额外 cmake 参数，如 -DASCEND_CANN_PACKAGE_PATH=/path/to/cann]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

echo "== Relu custom operator build =="
echo "Source dir : ${SCRIPT_DIR}"
echo "Build dir  : ${BUILD_DIR}"

mkdir -p "${BUILD_DIR}"

# 配置
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" "$@"

# 编译（Host 侧共享库 + Kernel 侧对象）
cmake --build "${BUILD_DIR}" -j8

# 安装到 build_out
cmake --install "${BUILD_DIR}"

echo "== Build success, output at: ${BUILD_DIR} =="
