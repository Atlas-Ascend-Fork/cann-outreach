#!/bin/bash
# ============================================================================
# run_test.sh — one-shot build + install + verify for the Gcd123 operator.
#
# Steps:
#   1. source the CANN environment (setenv.bash)
#   2. build the custom OPP (build.sh <soc>)
#   3. install the OPP (custom_opp_*.run)
#   4. generate 4D broadcast test data + numpy golden (scripts/gen_data.py)
#   5. run the operator on the NPU and write per-case outputs
#      (scripts/test_gcd123.py)
#   6. verify every case output against the golden
#      (scripts/verify_result.py --all)
#
# Usage:
#   ./run_test.sh [soc_version] [device_id]
#   defaults: ascend910b4, device 0
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SOC_VERSION="${1:-ascend910b4}"
DEVICE_ID="${2:-0}"

ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
if [ -f "${ASCEND_TOOLKIT_HOME}/bin/setenv.bash" ]; then
    source "${ASCEND_TOOLKIT_HOME}/bin/setenv.bash"
    echo "Sourced CANN env: ${ASCEND_TOOLKIT_HOME}"
else
    echo "WARNING: setenv.bash not found under ${ASCEND_TOOLKIT_HOME}; assuming env is already set."
fi

cd "${PROJECT_DIR}"

echo "=== [1/4] Building the operator (soc=${SOC_VERSION}) ==="
bash build.sh "${SOC_VERSION}"

echo ""
echo "=== [2/4] Installing the operator package ==="
PKG="$(ls build_out/custom_opp_*.run 2>/dev/null | head -n1)"
if [ -z "${PKG}" ]; then
    echo "ERROR: no custom_opp_*.run found under build_out/"
    exit 1
fi
bash "${PKG}" --install-path="${ASCEND_TOOLKIT_HOME}/opp"

echo ""
echo "=== [3/4] Generating test data and numpy golden ==="
python3 scripts/gen_data.py

echo ""
echo "=== [4/4] Running the operator on the NPU (device ${DEVICE_ID}) and verifying ==="
python3 scripts/test_gcd123.py --device "${DEVICE_ID}"
python3 scripts/verify_result.py --all data

echo ""
echo "All steps finished."
