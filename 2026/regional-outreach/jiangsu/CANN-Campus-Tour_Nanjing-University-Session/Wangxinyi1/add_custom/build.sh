#!/bin/bash
# add_custom 自定义算子构建脚本（CANN 8.x 自定义算子开发流程）
#
# 前置条件：
#   - Linux 环境，已安装 CANN 8.x toolkit 与固件
#   - 已配置 NPU 开发环境变量（set_env.sh）
#
# 用法：
#   cd add_custom && bash build.sh
set -e

ROOT=$(cd "$(dirname "$0")" && pwd)
BUILD=${ROOT}/build

# 1. 加载 CANN 环境（如 toolkit 安装路径不同请修改）
ASCEND_TOOLKIT=${ASCEND_AICPU_HOME:-/usr/local/Ascend/ascend-toolkit/latest}
source ${ASCEND_TOOLKIT}/set_env.sh

# 2. 编译 host 侧 Tiling，产出 libadd_custom_host.so
cmake -S ${ROOT}/op_host -B ${BUILD}/host -DCMAKE_BUILD_TYPE=Release
cmake --build ${BUILD}/host -j 8

# 3. 编译 Ascend C kernel，产出 libadd_custom_kernel.so
cmake -S ${ROOT}/op_kernel -B ${BUILD}/kernel -DCMAKE_BUILD_TYPE=Release
cmake --build ${BUILD}/kernel -j 8

# 4. 生成自定义算子包（msopbuild 参数随 CANN 小版本可能略有差异，
#    如报错请对照本地 CANN 文档的「自定义算子」章节调整）
msopbuild -gen \
    -json ${ROOT}/op_def/add_custom.json \
    -o ${BUILD}/add_custom_package \
    --op-path ${BUILD}/kernel/libadd_custom_kernel.so:${BUILD}/host/libadd_custom_host.so \
    --op-name add_custom

# 5. 安装自定义算子到 CANN 环境
msopbuild -install ${BUILD}/add_custom_package

echo "构建完成：${BUILD}/add_custom_package"
echo "可运行 test/test_add_custom.py 进行功能验证（需 NPU 设备）"
