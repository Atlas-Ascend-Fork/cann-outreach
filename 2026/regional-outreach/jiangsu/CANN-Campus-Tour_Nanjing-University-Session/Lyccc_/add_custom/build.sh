#!/bin/bash
# @file build.sh
# @brief add_custom 算子工程构建入口
#
# 用法:
#   ./build.sh              # 默认 Release 构建
#   ./build.sh clean        # 清理构建产物
#
# 说明:
#   构建前需已安装 CANN 开发包并 source 环境变量:
#     source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   可通过环境变量 ASCEND_CANN_PACKAGE_PATH 指定 CANN 包路径。

set -e

cur_path=$(dirname "$(readlink -f "$0")")
build_dir="${cur_path}/build"

# 清理
if [ "$1" = "clean" ]; then
    rm -rf "${build_dir}"
    echo "[INFO] cleaned ${build_dir}"
    exit 0
fi

# 定位 CANN 包路径
if [ -z "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
    else
        echo "[ERROR] CANN package not found, please install CANN and source set_env.sh first."
        exit 1
    fi
fi
echo "[INFO] ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}"

# 配置与编译
cmake -S "${cur_path}" -B "${build_dir}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}"
cmake --build "${build_dir}" -j

echo "[INFO] build done. artifacts in ${build_dir}"
