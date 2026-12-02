#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: CANN-Open-Software-License-2.0
#
# Build and run the add_custom CPU-debug verification (no NPU required).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SET_ENV="$(find /usr/local/Ascend -maxdepth 4 -name set_env.sh 2>/dev/null | head -1)"
if [ -z "$SET_ENV" ]; then
    echo "CANN set_env.sh not found." >&2
    exit 1
fi
# shellcheck disable=SC1090
set +u; source "$SET_ENV"; set -u
: "${ASCEND_HOME_PATH:?ASCEND_HOME_PATH is not set}"

SOC_VERSION="${SOC_VERSION:-Ascend910B1}"
LIB_ROOT="$ASCEND_HOME_PATH/tools/tikicpulib/lib"
for path in "$LIB_ROOT" "$LIB_ROOT/$SOC_VERSION" \
            "$ASCEND_HOME_PATH/runtime/lib64" "$ASCEND_HOME_PATH/lib64"; do
    if [ -d "$path" ]; then
        export LD_LIBRARY_PATH="$path:${LD_LIBRARY_PATH:-}"
    fi
done

bash "$ROOT/build.sh"
"$ROOT/build/add_custom_test"