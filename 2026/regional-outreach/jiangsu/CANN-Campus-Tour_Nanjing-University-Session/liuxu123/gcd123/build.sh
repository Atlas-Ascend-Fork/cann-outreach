#!/usr/bin/env bash
# Build entry of the gcd123 custom operator.
#
# Prerequisites (Linux + CANN toolkit):
#   source /usr/local/Ascend/cann/set_env.sh
# or set ASCEND_CANN_PACKAGE_PATH to the installed CANN root.
#
# Usage:
#   ./build.sh [soc_series] [vendor_name]
# Example:
#   ./build.sh ascend910b gcd123_vendor
#
# Output:
#   build_out/custom_opp_*.run  -- install with: ./build_out/custom_opp_*.run
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"
SOC_SERIES="${1:-ascend910b}"
VENDOR_NAME="${2:-gcd123_vendor}"

if [ -z "${ASCEND_CANN_PACKAGE_PATH:-}" ]; then
    echo "NOTE: ASCEND_CANN_PACKAGE_PATH is not set; relying on CANN set_env.sh."
fi

mkdir -p "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_SOC_SERIES="${SOC_SERIES}" \
    -Dvendor_name="${VENDOR_NAME}"

cmake --build "${BUILD_DIR}" --target binary package -j"$(nproc)"

echo ""
echo "Build finished. Operator package:"
ls -1 "${BUILD_DIR}"/custom_opp_*.run
echo "Install with: ./build_out/custom_opp_*.run"
