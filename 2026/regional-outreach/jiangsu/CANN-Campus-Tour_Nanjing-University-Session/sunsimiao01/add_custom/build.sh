#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: CANN-Open-Software-License-2.0
#
# Build entry for add_custom (CPU-debug target by default).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SET_ENV="$(find /usr/local/Ascend -maxdepth 4 -name set_env.sh 2>/dev/null | head -1)"
if [ -z "$SET_ENV" ]; then
    echo "CANN set_env.sh not found; install CANN toolkit first." >&2
    exit 1
fi
# shellcheck disable=SC1090
set +u; source "$SET_ENV"; set -u
: "${ASCEND_HOME_PATH:?ASCEND_HOME_PATH is not set}"

SOC_VERSION="${SOC_VERSION:-Ascend910B1}"
cd "$SCRIPT_DIR"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="$SOC_VERSION"
cmake --build build -j"$(nproc)"
echo "Build OK: $SCRIPT_DIR/build/add_custom_test (SOC_VERSION=$SOC_VERSION)"