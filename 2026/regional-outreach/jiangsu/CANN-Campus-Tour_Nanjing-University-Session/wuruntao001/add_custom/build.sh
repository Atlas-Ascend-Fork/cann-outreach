#!/bin/bash
# add_custom 算子编译脚本
# 用法: ./build.sh [-r]  (-r: 先清理 build 目录后重新编译)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 1. 检查 CANN 环境
if [ -z "${ASCEND_HOME_PATH}" ]; then
    CANN_DEFAULT="/usr/local/Ascend/ascend-toolkit/latest"
    if [ -d "${CANN_DEFAULT}" ]; then
        export ASCEND_HOME_PATH="${CANN_DEFAULT}"
        echo "[INFO] ASCEND_HOME_PATH 未设置，使用默认路径: ${ASCEND_HOME_PATH}"
    else
        echo "[ERROR] 未找到 CANN Toolkit，请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
        exit 1
    fi
fi

# 2. source CANN 环境变量（存在时）
if [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi

# 3. 可选清理
if [ "$1" = "-r" ]; then
    echo "[INFO] 清理旧的构建目录: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

# 4. 配置并编译
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

echo "[INFO] CMake 配置..."
cmake ..

echo "[INFO] 编译中..."
make -j"$(nproc)"

echo "[INFO] 编译完成，可执行文件: ${BUILD_DIR}/add_custom"
