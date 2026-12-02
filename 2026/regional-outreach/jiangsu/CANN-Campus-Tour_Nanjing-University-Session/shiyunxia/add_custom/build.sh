#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh [NPU|CPU]   默认 NPU
# 依赖: 已安装 CANN Toolkit 并执行 source ${ASCEND_HOME_PATH}/bin/setenv.bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_MODE=${1:-NPU}
BUILD_DIR="${SCRIPT_DIR}/build"

if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    elif [ -d "${HOME}/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_HOME_PATH="${HOME}/Ascend/ascend-toolkit/latest"
    else
        echo "ERROR: 未检测到 CANN Toolkit，请先 source setenv.bash 或设置 ASCEND_HOME_PATH"
        exit 1
    fi
fi
echo "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

if [ "${BUILD_MODE}" = "CPU" ]; then
    # CPU 模式：使用 bisai/clang 编译，可在 x86 上做功能仿真验证
    cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_MODE=CPU
else
    cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_MODE=NPU
fi

make -j$(nproc)
echo "build ${BUILD_MODE} mode done. 产物见 ${BUILD_DIR}"
