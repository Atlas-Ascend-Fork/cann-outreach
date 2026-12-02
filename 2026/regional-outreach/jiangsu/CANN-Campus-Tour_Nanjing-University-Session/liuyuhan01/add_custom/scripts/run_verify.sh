#!/usr/bin/env bash
# =============================================================================
# End-to-end verification entry for the add_custom operator.
#
# Flow: generate test data -> build the aclnn verifier -> run on device ->
#       compare against the reference result.
#
# Prerequisites:
#   1. CANN environment sourced:
#        source /usr/local/Ascend/ascend-toolkit/set_env.bash
#   2. Operator package installed:
#        cd build && ./<package>.run --install-path=${HOME}/
#      (this script sources ${HOME}/vendors/customize/bin/set_env.bash itself)
#   3. Python 3 with numpy:  pip install numpy
#
# Usage:
#   bash scripts/run_verify.sh                     # shape 4x2048, device 0
#   bash scripts/run_verify.sh "8,1024"            # custom 2-D shape
#   bash scripts/run_verify.sh "4,2048" 1          # custom deviceId
# =============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
SHAPE="${1:-4,2048}"
DEVICE_ID="${2:-0}"
VENDOR_DIR="${HOME}/vendors/customize"
WORK_DIR="${ROOT_DIR}/data"

# ---- 1. Environment checks ---------------------------------------------------
if [ -z "${ASC_HOME_PATH:-}" ] && [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "ERROR: CANN environment not set. Source it first:" >&2
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.bash" >&2
    exit 1
fi

if [ ! -d "${VENDOR_DIR}/opapi" ]; then
    echo "ERROR: installed operator package not found at ${VENDOR_DIR}." >&2
    echo "Install it first:" >&2
    echo "  cd ${ROOT_DIR}/build && ./<package>.run --install-path=\${HOME}/" >&2
    exit 1
fi

echo "[run_verify] sourcing operator package environment: ${VENDOR_DIR}/bin/set_env.bash"
# shellcheck disable=SC1091
source "${VENDOR_DIR}/bin/set_env.bash"

# ---- 2. Generate test data ---------------------------------------------------
mkdir -p "${WORK_DIR}"
python3 "${SCRIPT_DIR}/generate_test_data.py" --shape "${SHAPE}" --out-dir "${WORK_DIR}"

# ---- 3. Build the verifier (if needed) ---------------------------------------
VERIFY_DIR="${SCRIPT_DIR}/verify_add_custom"
if [ ! -x "${VERIFY_DIR}/build/verify_add_custom" ]; then
    cmake -S "${VERIFY_DIR}" -B "${VERIFY_DIR}/build"
    cmake --build "${VERIFY_DIR}/build" --parallel 8
fi

# ---- 4. Run ------------------------------------------------------------------
NPZ="$(ls "${WORK_DIR}"/add_custom_test_*.npz | tail -n 1)"
echo "[run_verify] running: ${VERIFY_DIR}/build/verify_add_custom ${NPZ} ${DEVICE_ID}"
"${VERIFY_DIR}/build/verify_add_custom" "${NPZ}" "${DEVICE_ID}"
