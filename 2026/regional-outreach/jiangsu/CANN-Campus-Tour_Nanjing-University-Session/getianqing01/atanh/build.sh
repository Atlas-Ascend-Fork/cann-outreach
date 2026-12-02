#!/bin/bash
# gcd123 算子构建入口。
# 用法: ./build.sh [目标产品系列，默认 ascend910b]
# 依赖: 已安装 CANN 开发套件（含 ASC CMake modules 与 AscendC 编译工具链），
#       并已 source CANN 环境变量（如 setenv.bash）。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
SOC_SERIES="${1:-ascend910b}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_SERIES}"
cmake --build "${BUILD_DIR}" --target binary package --parallel "$(nproc)"

echo "构建完成，产物位于: ${BUILD_DIR}"
