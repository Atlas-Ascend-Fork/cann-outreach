#!/bin/bash
# ============================================================================
# Gcd123 自定义算子工程编译入口脚本
#
# 用法：
#   ./build.sh                    # 默认 Release、单线程编译
#   ./build.sh -t Debug -j 8     # 指定编译类型与并行任务数
#
# 环境要求：Linux + CANN 环境（先执行 source /usr/local/Ascend/cann/set_env.sh）
# 编译产物：build_out/ 目录下的算子安装包（custom_opp_*.run）
# ============================================================================

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${SCRIPT_DIR}/build
OUTPUT_DIR=${SCRIPT_DIR}/build_out

BUILD_TYPE="Release"
JOBS=1

while getopts "t:j:" opt; do
    case ${opt} in
        t) BUILD_TYPE=${OPTARG} ;;
        j) JOBS=${OPTARG} ;;
        *) echo "usage: ./build.sh [-t Release|Debug] [-j <n>]"; exit 1 ;;
    esac
done

# CANN 安装路径与目标芯片型号，可通过环境变量覆盖
export ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}
export ASCEND_COMPUTE_UNIT=${ASCEND_COMPUTE_UNIT:-ascend910b}

rm -rf "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
    -DCMAKE_INSTALL_PREFIX="${OUTPUT_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" \
    -DASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT}"

cmake --build "${BUILD_DIR}" --target all -j "${JOBS}"
cmake --install "${BUILD_DIR}"

echo "build success, output: ${OUTPUT_DIR}"
