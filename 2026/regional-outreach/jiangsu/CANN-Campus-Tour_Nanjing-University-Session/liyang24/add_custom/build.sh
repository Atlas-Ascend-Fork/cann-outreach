#!/usr/bin/env bash
# =============================================================================
# add_custom 算子构建入口
#
# 用法:
#   ./build.sh           # 配置并构建，在 build/ 下生成 .run 算子安装包
#   ./build.sh clean     # 清理构建目录
#
# 前置条件: 已加载 CANN 环境变量
#   source $ASCEND_HOME/set_env.bash
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

if [ "${1:-}" = "clean" ]; then
    rm -rf "${BUILD_DIR}"
    echo "[build.sh] 已清理构建目录: ${BUILD_DIR}"
    exit 0
fi

if [ -z "${ASCEND_HOME:-}" ] && [ -z "${CANN_HOME:-}" ]; then
    echo "[build.sh] 警告: 未检测到 ASCEND_HOME / CANN_HOME"
    echo "          请先执行: source \$ASCEND_HOME/set_env.bash"
fi

cd "${SCRIPT_DIR}"

cmake -S . -B "${BUILD_DIR}"
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo "[build.sh] 构建完成，算子安装包(.run)位于: ${BUILD_DIR}"
