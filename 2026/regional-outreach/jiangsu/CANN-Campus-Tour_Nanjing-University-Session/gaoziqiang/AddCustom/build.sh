#!/bin/bash
# add_custom 算子编译入口脚本
# 用法: ./build.sh   （可先 source CANN 环境变量 set_env.sh）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

# 加载 CANN 环境变量（按实际安装路径调整）
if [ -z "${ASCEND_HOME_PATH}" ]; then
    for p in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann/latest; do
        if [ -d "${p}" ]; then
            source "${p}/set_env.sh" 2>/dev/null || true
            export ASCEND_HOME_PATH="${p}"
            break
        fi
    done
fi

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" "$@"
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo "=========================================================="
echo "编译完成，算子安装包位于: ${BUILD_DIR}/custom_opp_*.run"
