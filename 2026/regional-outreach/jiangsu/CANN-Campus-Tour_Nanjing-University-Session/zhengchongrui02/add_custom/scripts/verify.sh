#!/bin/bash
# verify.sh -- verify the built add_custom operator
# Usage: ./scripts/verify.sh [SOC_VERSION]

set -e

SOC_VERSION=${1:-${ASCEND_SOC_VERSION:-Ascend910B1}}
CUR_DIR=$(dirname "$(readlink -f "$0")")
ROOT_DIR=$(dirname "$CUR_DIR")

if [ -z "$ASCEND_HOME_PATH" ]; then
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
export ASCEND_HOME_PATH

echo "=== verifying add_custom on $SOC_VERSION ==="

# 1. check kernel binary / op library exist
if [ ! -f "$ROOT_DIR/build" ] && [ -z "$(find $ROOT_DIR -name 'libcust_opframework*' -o -name 'add_custom_kernel*' 2>/dev/null)" ]; then
    echo "WARN: no build artifacts found, run ./build.sh first"
fi

# 2. run python verification if aicpu/aclrunner environment is available
python3 "$CUR_DIR/test_add_custom.py" --soc "$SOC_VERSION"

echo "=== verification finished ==="
