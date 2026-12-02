#!/bin/bash
# ============================================================
# add_custom operator - verification runner
#
# Usage:   ./scripts/test_add_custom.sh
# Prereq:  1) CANN environment sourced (ASCEND_HOME_PATH set)
#          2) Operator built & packaged (cd .. && ./build.sh)
#
# This script enables the custom operator via ASCEND_CUSTOM_OPP_PATH
# and then runs the Python functional verification.
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
OP_PACKAGE_DIR="${PROJECT_DIR}/op_package"

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] ASCEND_HOME_PATH is not set. Please source set_env.sh first, e.g.:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

if [ ! -d "${OP_PACKAGE_DIR}" ]; then
    echo "[ERROR] Op package not found: ${OP_PACKAGE_DIR}"
    echo "Build the operator first:  cd ${PROJECT_DIR} && ./build.sh"
    exit 1
fi

# Enable the custom operator for this process.
export ASCEND_CUSTOM_OPP_PATH="${OP_PACKAGE_DIR}"
echo "[INFO] ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"

# Run the functional verification.
python3 "${SCRIPT_DIR}/test_add_custom.py"
