#!/bin/bash
#
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# add_custom 算子打包脚本
# 将 build/ 目录下的编译产物整理为 CANN 自定义算子包目录
# 用法: bash scripts/package.sh [输出目录]
#       默认输出目录: <工程根目录>/output/add_custom_op

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(dirname "${SCRIPT_DIR}")
BUILD_DIR="${PROJECT_DIR}/build"

OUTPUT_DIR=${1:-"${PROJECT_DIR}/output/add_custom_op"}
OP_BIN_DIR="${OUTPUT_DIR}/operator/add_custom/bin"

# 检查构建目录
if [ ! -d "${BUILD_DIR}" ]; then
    echo "[ERROR] 未找到构建目录 ${BUILD_DIR}，请先执行 bash build.sh"
    exit 1
fi

# 查找构建产物
HOST_SO=$(find "${BUILD_DIR}/op_host" -maxdepth 2 -name "libadd_custom_host.so" -type f | head -n 1)
KERNEL_SO=$(find "${BUILD_DIR}/op_kernel" -maxdepth 2 -name "*.so" -type f | head -n 1)

if [ -z "${HOST_SO}" ] || [ -z "${KERNEL_SO}" ]; then
    echo "[ERROR] 未找到完整构建产物 (libadd_custom_host.so / kernel .so)，请先执行 bash build.sh"
    exit 1
fi

# 生成自定义算子包目录结构
mkdir -p "${OP_BIN_DIR}"

cp -f "${HOST_SO}" "${OP_BIN_DIR}/"
cp -f "${KERNEL_SO}" "${OP_BIN_DIR}/"

echo "=================================================="
echo "打包成功, 自定义算子包目录: ${OUTPUT_DIR}"
find "${OUTPUT_DIR}" -type f | sed 's/^/  /'
echo "=================================================="
echo "使用方式: export ASCEND_CUSTOM_OPP_PATH=${OUTPUT_DIR}"
