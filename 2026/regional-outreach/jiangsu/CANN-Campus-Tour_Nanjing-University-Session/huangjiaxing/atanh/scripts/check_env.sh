#!/usr/bin/env bash
# check_env.sh
# Verify that the CANN (Ascend) development environment is available for
# building the atanh operator.
set -euo pipefail

echo "==> Checking CANN environment for atanh operator build"

# 1. Locate the CANN toolkit.
ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
if [ ! -d "${ASCEND_HOME}" ]; then
    echo "[FAIL] CANN toolkit not found at: ${ASCEND_HOME}"
    echo "       Please set ASCEND_HOME to your CANN install path."
    exit 1
fi
echo "[OK] CANN toolkit found at: ${ASCEND_HOME}"

# 2. Check the set_env script.
if [ ! -f "${ASCEND_HOME}/set_env.sh" ]; then
    echo "[WARN] set_env.sh not found under ${ASCEND_HOME}; build.sh may need adjustment."
else
    echo "[OK] set_env.sh found."
fi

# 3. Check whether an NPU device is present (best effort).
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info || true
else
    echo "[WARN] npu-smi not found in PATH; cannot query NPU devices."
fi

echo "==> Environment check complete."
