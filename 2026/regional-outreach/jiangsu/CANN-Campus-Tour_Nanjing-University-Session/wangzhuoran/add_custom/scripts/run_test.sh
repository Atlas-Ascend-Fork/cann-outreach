#!/bin/bash
# =============================================================================
# add_custom operator - ST (system test) verification script.
#
# Runs the operator ST test case (add_custom_case.json) on the Ascend NPU using
# the msopst tool provided by the CANN toolkit.
#
# Prerequisites:
#   1. The operator is built AND deployed (see ../build.sh).
#   2. An Ascend NPU is available in the run environment.
#
# Usage:
#   ./run_test.sh
#
# Environment:
#   SOC                          : AI processor model (default: ascend910b)
#   ASCEND_CANN_PACKAGE_PATH / ASCEND_HOME_PATH : CANN toolkit path
# =============================================================================

script_path=$(realpath $(dirname $0))
cd "$script_path" || exit 1

# AI processor model (replace with the actual model of the run environment).
SOC="${SOC:-ascend910b}"

# CANN toolkit path.
CANN_PATH="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/latest}}"
export DDK_PATH="${CANN_PATH}"
export NPU_HOST_LIB="${CANN_PATH}/runtime/lib64/stub"

# msopst tool location.
MSOPST_BIN="${CANN_PATH}/python/site-packages/bin/msopst"
if [ ! -x "${MSOPST_BIN}" ]; then
    echo "[ERROR] msopst not found at: ${MSOPST_BIN}"
    echo "        Please check the CANN toolkit path: ${CANN_PATH}"
    exit 1
fi

# Output directory for the generated test artifacts and report.
OUT_DIR="${script_path}/../build_out/st_test"
mkdir -p "${OUT_DIR}"

# Generate and execute the ST test case.
"${MSOPST_BIN}" run -i "${script_path}/add_custom_case.json" -soc "${SOC}" -out "${OUT_DIR}"
if [ $? -ne 0 ]; then
    echo "[ERROR] ST test failed. See the report under: ${OUT_DIR}"
    exit 1
fi

echo "[INFO] ST test finished. Report directory: ${OUT_DIR}"
echo "       Check the 'st_report.json' in that directory for details."
