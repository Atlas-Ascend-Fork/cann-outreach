#!/bin/bash
# Gcd123 算子构建入口
# 用法: bash build.sh
# 说明: 依赖 CANN 环境变量（可先 source ~/Ascend/ascend-toolkit/set_env.sh），
#       脚本内部会自动尝试加载。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

# 加载 CANN 环境（路径可按实际安装位置调整）
if [ -f "${HOME}/Ascend/ascend-toolkit/set_env.sh" ]; then
    source "${HOME}/Ascend/ascend-toolkit/set_env.sh"
elif [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
    source "/usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

echo "[gcd123] cleaning old build directory: ${BUILD_DIR}"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

echo "[gcd123] configuring with cmake..."
cd "${BUILD_DIR}"
cmake "${SCRIPT_DIR}"

echo "[gcd123] building..."
make -j8

echo "[gcd123] build finished. Outputs are in: ${BUILD_DIR}"
