#!/usr/bin/env bash
# Copyright (c) 2026 AtomGit
# SPDX-License-Identifier: Apache-2.0
# 编译 op_kernel 到 CCE kernel .so（需在 NPU 开发机 / 已配置 CANN 环境执行）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CANN_PKG_PATH="${CANN_PKG_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
CCE="${CANN_PKG_PATH}/bin/ccec"

if [[ ! -x "$CCE" ]]; then
    echo "ERROR: ccec not found at $CCE. Set CANN_PKG_PATH or source the CANN env." >&2
    exit 1
fi

mkdir -p build
"$CCE" -x -O2 -g -mt ${SOC_VERSION:-ascend910b} \
    -I op_kernel \
    -I "${ASCEND_CANN_PATH:+$ASCEND_CANN_PATH}/include" \
    -o build/gcd123_kernel.so \
    op_kernel/gcd123.h \
    -DTILING=1

echo "Build OK -> build/gcd123_kernel.so"
