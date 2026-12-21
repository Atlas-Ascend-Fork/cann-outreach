#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"

echo "[INFO] Relu verification script"
echo "[INFO] Project root: ${PROJECT_ROOT}"

if [ -z "${ASCEND_CANN_INSTALL_PATH}" ]; then
    echo "[ERROR] ASCEND_CANN_INSTALL_PATH is not set. Please source CANN env script first."
    exit 1
fi

# Default shape: [2, 3, 4, 5]
SHAPE="${1:-2,3,4,5}"

echo "[INFO] Testing shape: ${SHAPE}"

# Run the Python verification script.
python3 "${SCRIPT_DIR}/test_relu.py" --shape "${SHAPE}"

echo "[INFO] Verification complete."