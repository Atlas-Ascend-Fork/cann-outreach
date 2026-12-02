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
# Gcd123 Ascend C Kernel 直调构建/运行脚本
# 编译 -> 逐用例生成数据 -> 运行 kernel -> 精度验证
#
# 用法：
#   bash build.sh                 # 完整流程（编译 + 4 个广播用例）
#   bash build.sh --build-only    # 只编译，不运行
#   bash build.sh --skip-build    # 复用 build/gcd123，只跑用例
#   bash build.sh --cpu-only      # 只跑 CPU 侧算法/广播一致性检查（无需 CANN/NPU）
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_NAME="gcd123"
SKIP_BUILD=0
CPU_ONLY=0
BUILD_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
        --build-only) BUILD_ONLY=1 ;;
        --cpu-only)   CPU_ONLY=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

# 目标机默认 python3；本机测试可通过 PYTHON=<interpreter> 覆盖。
PYTHON_BIN="${PYTHON:-python3}"

if [ "${CPU_ONLY}" -eq 1 ]; then
    echo "=== CPU-side reference check (no CANN/NPU required) ==="
    ${PYTHON_BIN} scripts/cpu_ref_check.py || die "cpu_ref_check.py failed"
    exit 0
fi

echo "=== [1/4] 设置 CANN 环境 ==="
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    if [ -n "${ASCEND_TOOLKIT_HOME:-}" ]; then
        export ASCEND_HOME_PATH="${ASCEND_TOOLKIT_HOME}"
    else
        die "ASCEND_HOME_PATH 未设置，请先 source CANN 的 set_env.sh"
    fi
fi
if [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1090
    source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"
fi

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -x "build/${OP_NAME}" ] || die "--skip-build 指定但 build/${OP_NAME} 不存在，请先完整编译"
    echo "=== [2/4] 跳过编译（复用 build/${OP_NAME}）==="
else
    echo "=== [2/4] 编译 ==="
    mkdir -p build
    ( cd build && cmake .. && make -j"$(nproc)" ) || die "编译失败"
fi

if [ "${BUILD_ONLY}" -eq 1 ]; then
    echo "=== 编译完成：build/${OP_NAME} ==="
    exit 0
fi

echo "=== [3/4] CPU 侧算法/广播一致性检查 ==="
${PYTHON_BIN} scripts/cpu_ref_check.py || die "cpu_ref_check.py failed"

echo "=== [4/4] 逐用例运行 kernel 并比对 ==="
PRESETS="same scalar broadcast edge"
for preset in ${PRESETS}; do
    echo "--- case: ${preset} ---"
    ( cd build && ${PYTHON_BIN} ../scripts/gen_data.py --preset "${preset}" ) \
        || die "gen_data.py failed for ${preset}"
    ( cd build && rm -f output/output.bin && "./${OP_NAME}" ) \
        || die "kernel run failed for ${preset}"
    ( cd build && ${PYTHON_BIN} ../scripts/verify_result.py output/output.bin output/golden.bin ) \
        || die "verify failed for ${preset}"
done

echo "=== 完成：全部用例通过 ==="
