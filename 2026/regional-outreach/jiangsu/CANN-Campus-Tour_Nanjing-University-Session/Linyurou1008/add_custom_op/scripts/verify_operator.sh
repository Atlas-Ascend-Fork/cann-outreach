#!/bin/bash
# add_custom operator verification script
# Tests the operator with sample data

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
PYTHON_SCRIPT="${PROJECT_DIR}/scripts/test_add_custom.py"

echo "=== Testing add_custom operator ==="

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found"
    exit 1
fi

# Run the test
python3 "${PYTHON_SCRIPT}"

echo "=== Test complete ==="