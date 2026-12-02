#!/usr/bin/env bash
# =============================================================================
# build.sh — build the add_custom Ascend C operator
#
# Usage:
#   ./build.sh                     # build with default ASCEND_HOME
#   ASCEND_HOME=/opt/ascend-toolkit ./build.sh
#
# Output:
#   build/add_custom/libadd_custom_kernel.so   (AOT operator library)
#   build/add_custom/example/add_custom_example (test binary)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# Resolve ASCEND_HOME (env var takes priority)
ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"

if [ ! -d "${ASCEND_HOME}/ascendc" ]; then
    echo "ERROR: Ascend C SDK not found at ${ASCEND_HOME}/ascendc"
    echo "Please set ASCEND_HOME to the correct path, e.g.:"
    echo "  export ASCEND_HOME=/opt/ascend-toolkit/latest"
    exit 1
fi

echo "=== add_custom build ==="
echo "ASCEND_HOME = ${ASCEND_HOME}"

# Parallelism
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DASCEND_HOME="${ASCEND_HOME}" \
    -DCMAKE_BUILD_TYPE=Release

make -j"${JOBS}"

echo ""
echo "=== Build complete ==="
echo "Operator library : ${BUILD_DIR}/add_custom/libadd_custom_kernel.so"
echo "Example binary   : ${BUILD_DIR}/add_custom/example/add_custom_example"
echo ""
echo "Run the example:"
echo "  ${BUILD_DIR}/add_custom/example/add_custom_example"
