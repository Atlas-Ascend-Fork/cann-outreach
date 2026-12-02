# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# add_custom 算子构建脚本
# ----------------------------------------------------------------------------
# 前置条件：已安装 CANN，且已 source ${ASCEND_HOME_PATH}/set_env.sh
#
# 用法：
#   bash build.sh                  # 只编译（产物：build/add_custom）
#   bash build.sh --clean          # 清掉 build/ 后重新编译
#   bash build.sh --run 512 4096   # 编译 + 生成数据 + 运行 kernel + 精度验证
#
# 可选环境变量：
#   NPU_ARCH   目标架构，默认 dav-2201（Atlas A2 系列 / 910B）；A5 用 dav-3510
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

BUILD_DIR="${SCRIPT_DIR}/build"
OP_NAME="add_custom"
NPU_ARCH="${NPU_ARCH:-dav-2201}"

RUN_AFTER_BUILD=0
CLEAN=0
SHAPE=()

for arg in "$@"; do
    case "${arg}" in
        --clean) CLEAN=1 ;;
        --run)   RUN_AFTER_BUILD=1 ;;
        *)       SHAPE+=("${arg}") ;;
    esac
done

# 默认 shape 与 op_host/add_custom.asc 中的 DEFAULT_N2 / DEFAULT_N1 保持一致
N2="${SHAPE[0]:-512}"
N1="${SHAPE[1]:-4096}"

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "错误：请先 source CANN 环境变量，例如："
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

if [ "${CLEAN}" -eq 1 ]; then
    echo "=== 清理 ${BUILD_DIR} ==="
    rm -rf "${BUILD_DIR}"
fi

echo "=== 编译（npu-arch=${NPU_ARCH}） ==="
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake .. -DNPU_ARCH="${NPU_ARCH}"
make -j"$(nproc)"

echo "=============================================="
echo "构建完成，可执行文件：${BUILD_DIR}/${OP_NAME}"
echo "=============================================="

if [ "${RUN_AFTER_BUILD}" -eq 1 ]; then
    echo "=== 生成测试数据（shape = [${N2}, ${N1}]） ==="
    python3 ../scripts/gen_data.py "${N2}" "${N1}"

    echo "=== 运行 Kernel ==="
    mkdir -p output
    rm -f output/output.bin   # 防止上一次运行的旧结果被误当作本次结果
    "./${OP_NAME}" "${N2}" "${N1}"

    echo "=== 精度验证 ==="
    python3 ../scripts/verify_result.py output/output.bin output/golden.bin
fi
