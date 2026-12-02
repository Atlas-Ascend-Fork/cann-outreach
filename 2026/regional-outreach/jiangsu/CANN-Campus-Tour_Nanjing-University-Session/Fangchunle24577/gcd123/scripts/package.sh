#!/usr/bin/env bash
# Gcd123 算子打包脚本：将构建产物组装为自定义算子包
# 用法：先执行 ./build.sh，再执行 bash scripts/package.sh [输出目录]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${PROJECT_DIR}/build"
OUT_DIR="${1:-${PROJECT_DIR}/gcd123_ops}"

: "${ASCEND_HOME_PATH:?未设置 ASCEND_HOME_PATH，请先执行: source <CANN安装目录>/set_env.sh}"

if [ ! -f "${BUILD_DIR}/gcd123.o" ] || [ ! -f "${BUILD_DIR}/libgcd123_op_host.so" ]; then
    echo "未找到构建产物（${BUILD_DIR}/gcd123.o 或 libgcd123_op_host.so），请先执行: ./build.sh" >&2
    exit 1
fi

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/op_host" "${OUT_DIR}/op_kernel"

# 算子包结构：op_host 放算子定义与推导库，op_kernel 放 AscendC 内核
cp "${PROJECT_DIR}/op_host/gcd123.json" "${OUT_DIR}/op_host/"
cp "${BUILD_DIR}/libgcd123_op_host.so" "${OUT_DIR}/op_host/"
cp "${BUILD_DIR}/gcd123.o" "${OUT_DIR}/op_kernel/"

echo "打包完成：${OUT_DIR}"
echo "  op_host/   gcd123.json + libgcd123_op_host.so"
echo "  op_kernel/ gcd123.o"
echo "按 CANN 自定义算子接入指南，将该目录注册到框架（MindSpore / torch-npu）后即可调用。"
