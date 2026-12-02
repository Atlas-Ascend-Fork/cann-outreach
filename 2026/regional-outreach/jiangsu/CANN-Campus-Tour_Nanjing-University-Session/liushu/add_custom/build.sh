#!/bin/bash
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
# 构建入口 - AddCustom 算子
#
# 用法：
#   bash build.sh              # 编译 + 生成数据 + 运行 + 精度校验
#   bash build.sh --build-only # 只编译
#   bash build.sh --skip-build # 复用已有 build/ 产物，直接运行
#
# 前置：已 source ${ASCEND_HOME_PATH}/set_env.sh（脚本内会自动 source）
# 退出码：0 成功；1 任一环节失败
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_NAME="add_custom"
BUILD_ONLY=0
SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --build-only) BUILD_ONLY=1 ;;
        --skip-build) SKIP_BUILD=1 ;;
        *) echo "未知参数: $arg" >&2; exit 1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

# 1. CANN 环境
echo "=== [1/4] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先配置 CANN 环境"
# shellcheck disable=SC1090
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"

# 2. 编译
if [ "${SKIP_BUILD}" -eq 1 ]; then
    echo "=== [2/4] 跳过编译（复用已有产物）==="
    [ -x "build/${OP_NAME}" ] || die "--skip-build 指定但 build/${OP_NAME} 不存在"
else
    echo "=== [2/4] 编译 ==="
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release || die "cmake 配置失败"
    cmake --build build -j"$(nproc)" || die "make 编译失败"
fi

[ "${BUILD_ONLY}" -eq 1 ] && { echo "=== 仅编译完成 ==="; exit 0; }

# 3. 生成输入数据与 golden
echo "=== [3/4] 生成测试数据 ==="
cd build
python3 ../scripts/gen_data.py || die "gen_data.py 执行失败"

# 4. 运行 Kernel 并校验
echo "=== [4/4] 运行 Kernel ==="
rm -f output/output_*.bin
"./${OP_NAME}" || die "Kernel 运行失败"

echo "=== 精度校验 ==="
python3 ../scripts/verify_result.py || die "精度校验失败"

echo "=== 全部通过 ==="
exit 0
