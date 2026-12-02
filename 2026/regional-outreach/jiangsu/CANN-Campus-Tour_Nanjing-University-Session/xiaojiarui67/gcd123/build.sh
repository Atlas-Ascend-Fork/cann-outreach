#!/bin/bash
# Gcd123 算子工程构建入口
# 用法：./build.sh
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"
TARGET_SOC=""

# 可通过 ./build.sh ascend910_93 指定 SoC 型号（须与 CMakeLists/OpDef 中的型号一致）
if [ $# -ge 1 ]; then
    TARGET_SOC="$1"
fi

# 定位 CANN 软件包安装路径
if [ -z "${ASCEND_HOME_PATH}" ]; then
    for d in /usr/local/Ascend/ascend-toolkit/latest \
             "${HOME}/Ascend/ascend-toolkit/latest" \
             /ascend/ascend-toolkit/latest; do
        if [ -d "${d}" ]; then
            export ASCEND_HOME_PATH="${d}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME_PATH}" ] || [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 软件包，请先 source set_env.sh 或设置 ASCEND_HOME_PATH 环境变量。" >&2
    exit 1
fi
echo "[INFO] CANN 安装路径: ${ASCEND_HOME_PATH}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${TARGET_SOC:-ascend910b}"
cmake --build "${BUILD_DIR}" --target binary package --parallel "$(nproc)"

echo "[INFO] 构建完成，产物位于 ${BUILD_DIR} 目录下（.run 算子安装包）。"
