#!/usr/bin/env bash
# Copyright (c) 2026 AtomGit
# SPDX-License-Identifier: Apache-2.0
# 一键编译：kernel .so + host 插件（需在 NPU 开发机 / 已配置 CANN 环境执行）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# 1) 编译 op_kernel
bash scripts/build_kernel.sh

# 2) 编译 op_host（host 插件，需要 CANN op_def 工具链）
if command -v opbgen >/dev/null 2>&1; then
    opbgen --op-name gcd123 \
        --op-def op_host/gcd123.cc \
        --tiling op_host/gcd123.cc \
        --out build/ \
        --so
    echo "Host plugin OK -> build/"
else
    echo "WARN: opbgen not found, skip host plugin build (kernel .so only)." >&2
fi

echo "Done."
