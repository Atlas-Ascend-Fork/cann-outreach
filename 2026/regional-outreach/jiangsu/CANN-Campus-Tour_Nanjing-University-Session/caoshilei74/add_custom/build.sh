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

# add_custom 算子构建入口
# 用法: bash build.sh

# 获取脚本所在目录（工程根目录）
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# 检查 CANN 环境变量
if [ -z "${ASCEND_HOME_PATH}" ] && [ -z "${ASCEND_AISTUDIO_HOME}" ]; then
    echo "[ERROR] 未检测到 ASCEND_HOME_PATH / ASCEND_AISTUDIO_HOME 环境变量。"
    echo "请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

# 统一导出 ASCEND_AISTUDIO_HOME，供 CMake 使用
export ASCEND_AISTUDIO_HOME=${ASCEND_AISTUDIO_HOME:-${ASCEND_HOME_PATH}}

# 进入工程根目录
cd "${SCRIPT_DIR}" || exit 1

# 创建构建目录
BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}" || exit 1

# 配置
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=17 \
    -DASCEND_AISTUDIO_HOME="${ASCEND_AISTUDIO_HOME}"
if [ $? -ne 0 ]; then
    echo "[ERROR] CMake 配置失败"
    exit 1
fi

# 编译
make -j4
if [ $? -ne 0 ]; then
    echo "[ERROR] 编译失败"
    exit 1
fi

# 输出构建结果
echo "=================================================="
echo "构建成功，产物位置:"
echo "  Host 库  : ${BUILD_DIR}/op_host/"
echo "  Kernel 库: ${BUILD_DIR}/op_kernel/"
echo "=================================================="
echo "下一步可执行: bash scripts/package.sh 打包自定义算子"
