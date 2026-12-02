#!/bin/bash
# =============================================================================
# add_custom 自定义算子构建入口
#
# 用法：
#   1. source CANN 环境（路径以实际安装为准）：
#        source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
#   2. 执行构建：
#        ./build.sh
#
# 产物：
#   build/custom_ops/add_custom/  自定义算子包（可直接用于验证）
# =============================================================================
set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

# 1. 检查 CANN 环境
if [ -z "${CANN_HOME}" ] || [ ! -f "${CANN_HOME}/set_env.sh" ]; then
    echo "[ERROR] 未检测到 CANN 环境（CANN_HOME 未设置或 set_env.sh 不存在）。"
    echo "        请先执行: source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh"
    exit 1
fi
# shellcheck disable=SC1091
source "${CANN_HOME}/set_env.sh"
echo "[INFO] CANN_HOME = ${CANN_HOME}"

# 2. cmake 配置 + 构建
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake "${ROOT_DIR}" -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)"

echo ""
echo "[OK] 构建完成。"
echo "     自定义算子包目录: ${BUILD_DIR}/custom_ops/add_custom"
echo "     验证: python ${ROOT_DIR}/scripts/verify_add_custom.py --op-package ${BUILD_DIR}/custom_ops/add_custom"
