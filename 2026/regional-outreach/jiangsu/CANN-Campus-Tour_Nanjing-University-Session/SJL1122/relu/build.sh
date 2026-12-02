#!/bin/bash
# build.sh — 编译 Relu 自定义算子工程，生成算子包
# 用法：bash build.sh [-h]
set -e

# 当前脚本目录与工程根目录
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
BUILD_DIR="${PROJECT_ROOT}/build"
OUTPUT_DIR="${PROJECT_ROOT}/build_out"

# 可按实际环境修改：目标 SoC 型号
SOC_VERSION=${SOC_VERSION:-ascend910b1}
# 可按实际环境修改：算子编程语言
BUILD_TYPE=${BUILD_TYPE:-Release}

help() {
    echo "Usage: bash build.sh [OPTION]"
    echo "  SOC_VERSION=<soc>    目标芯片型号（默认 ascend910b1，可选 ascend310p3 等）"
    echo "  BUILD_TYPE=<type>    编译类型（默认 Release）"
    echo "Example: SOC_VERSION=ascend910b1 bash build.sh"
}

# 参数校验
if [ "$1" == "-h" ] || [ "$1" == "--help" ]; then
    help
    exit 0
fi

echo "[INFO] 工程根目录：${PROJECT_ROOT}"
echo "[INFO] 目标芯片：${SOC_VERSION}"

# 检查 CANN 环境
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    elif [ -d "${HOME}/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_HOME_PATH=${HOME}/Ascend/ascend-toolkit/latest
    else
        echo "[ERROR] 未检测到 CANN Toolkit，请先安装并 source set_env.sh"
        exit 1
    fi
fi
source "${ASCEND_HOME_PATH}/bin/setenv.bash" 2>/dev/null || true

# 清理并创建构建目录
rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"

cd "${BUILD_DIR}"

echo "[INFO] 开始生成构建文件..."
cmake -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
      -DSOC_VERSION="${SOC_VERSION}" \
      "${PROJECT_ROOT}"

echo "[INFO] 开始编译..."
make -j$(nproc)
make package

echo "[INFO] 编译完成，算子包位于：${OUTPUT_DIR}"
