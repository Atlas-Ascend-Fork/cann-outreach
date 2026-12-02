#!/usr/bin/env bash
# 初始化 CANN 算子开发环境变量
# 用法: source scripts/setup_env.sh [ASCEND_HOME_PATH]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -n "${1:-}" ]]; then
    export ASCEND_HOME_PATH="$1"
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    if [[ -d "/usr/local/Ascend/cann" ]]; then
        export ASCEND_HOME_PATH="/usr/local/Ascend/cann"
    else
        echo "[ERROR] 未检测到 ASCEND_HOME_PATH，请通过以下方式之一设置："
        echo "  1) source scripts/setup_env.sh /your/ascend_home_path"
        echo "  2) export ASCEND_HOME_PATH=/your/ascend_home_path"
        exit 1
    fi
fi

export ASCEND_SOC_SERIES="${ASCEND_SOC_SERIES:-ascend910b}"
export CMAKE_MODULE_PATH="${CMAKE_MODULE_PATH}:${ASCEND_HOME_PATH}/ops/ascendc/CMake"

echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
echo "[INFO] ASCEND_SOC_SERIES=${ASCEND_SOC_SERIES}"
echo "[INFO] PROJECT_DIR=${PROJECT_DIR}"
