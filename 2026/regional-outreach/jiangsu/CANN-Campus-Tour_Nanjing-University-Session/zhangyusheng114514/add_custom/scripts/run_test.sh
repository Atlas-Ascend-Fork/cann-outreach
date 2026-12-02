#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# One-click build -> generate data -> run on Ascend NPU -> verify precision.
#
# Usage:
#   bash scripts/run_test.sh [N2] [N1] [blockDim]
#
# Defaults: N2=8, N1=2048, blockDim=8.
# Environment:
#   ASCEND_HOME_PATH / ASCEND_CANN_PACKAGE_PATH   CANN installation
#   SOC_VERSION                                   target SoC (default Ascend910B1)
#   PYTHON_BIN                                    Python interpreter (default python3)
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

N2="${1:-8}"
N1="${2:-2048}"
BLOCK_DIM="${3:-8}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for env_script in \
        "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
        "/usr/local/Ascend/ascend-toolkit/latest/set_env.sh" \
        "${HOME}/Ascend/ascend-toolkit/set_env.sh"; do
        if [[ -f "${env_script}" ]]; then
            # shellcheck disable=SC1090
            source "${env_script}"
            break
        fi
    done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "[ERROR] ASCEND_HOME_PATH is not set. Source the CANN set_env.sh first." >&2
    exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "[ERROR] Python interpreter '${PYTHON_BIN}' was not found." >&2
    exit 1
fi

echo "[INFO] ===== 1/4 build add_custom ====="
bash "${PROJECT_ROOT}/build.sh"

echo "[INFO] ===== 2/4 generate float16 inputs and golden output ====="
"${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/gen_data.py" --n2 "${N2}" --n1 "${N1}"

echo "[INFO] ===== 3/4 run add_custom on Ascend NPU ====="
"${PROJECT_ROOT}/build/add_custom" "${N2}" "${N1}" "${BLOCK_DIM}"

echo "[INFO] ===== 4/4 verify precision ====="
"${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/verify_result.py"

echo "[INFO] add_custom test finished successfully"
