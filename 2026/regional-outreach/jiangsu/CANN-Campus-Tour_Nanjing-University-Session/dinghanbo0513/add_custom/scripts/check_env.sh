#!/usr/bin/env bash
#
# Lightweight environment check for building/running the add_custom operator.
# It never compiles, installs, or executes the operator.
#
set -eo pipefail

ok=0

check_cmd() {
    local name="$1"
    if command -v "$name" >/dev/null 2>&1; then
        echo "[OK]   $name: $(command -v "$name")"
    else
        echo "[FAIL] $name not found in PATH"
        ok=1
    fi
}

echo "== add_custom environment check =="

if [[ -n "${ASCEND_HOME_PATH:-}" && -d "${ASCEND_HOME_PATH}" ]]; then
    echo "[OK]   ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
else
    echo "[WARN] ASCEND_HOME_PATH is not set; build.sh will try common locations."
fi

check_cmd cmake
check_cmd python3
check_cmd bash

if command -v npu-smi >/dev/null 2>&1; then
    echo "[OK]   npu-smi: $(command -v npu-smi)"
else
    echo "[WARN] npu-smi not found; device execution will not be available."
fi

if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
    if [[ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]]; then
        echo "[OK]   CANN setenv: ${ASCEND_HOME_PATH}/bin/setenv.bash"
    elif [[ -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
        echo "[OK]   CANN setenv: ${ASCEND_HOME_PATH}/set_env.sh"
    else
        echo "[WARN] no CANN setenv script found under ASCEND_HOME_PATH."
    fi
fi

if [[ "$ok" -ne 0 ]]; then
    echo "Environment check failed."
    exit 1
fi

echo "Environment check finished."
