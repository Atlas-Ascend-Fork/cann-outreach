#!/usr/bin/env bash
# 一键编译 AddCustom 算子
# 用法:
#   ./build.sh                 # 使用默认 build/ 目录
#   ./build.sh [BUILD_DIR]      # 指定构建目录
#
# 前置条件:
#   1. 已安装 CANN 工具链（默认路径 /usr/local/Ascend/cann）
#   2. 已设置 ASCEND_HOME_PATH，或通过参数指定
#   3. 已安装 cmake >= 3.10 与 make

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${1:-${SCRIPT_DIR}/build}"

# 加载环境变量（若 ASCEND_HOME_PATH 已设置则无需传参）
source "${SCRIPT_DIR}/scripts/setup_env.sh"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
      -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES}" \
      "${SCRIPT_DIR}"

make -j"$(nproc)"

echo "=============================================="
echo "构建成功，产物目录: ${BUILD_DIR}"
echo "=============================================="
echo "算子包 (ops):   ${BUILD_DIR}/cust/ops/"
echo "Tiling 库:      ${BUILD_DIR}/cust/tiling/"
echo "Kernel 库:      ${BUILD_DIR}/cust/ops/ascend910b/cust_kernel/"
