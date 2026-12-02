#!/bin/bash
set -euo pipefail

BASE_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_PATH="${BASE_PATH}/build"
SOC_VERSION="${SOC_VERSION:-ascend910b}"
THREADS="${THREADS:-$(nproc)}"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    export ASCEND_HOME_PATH="/usr/local/Ascend/cann"
fi

if [[ ! -d "${ASCEND_HOME_PATH}" ]]; then
    echo "CANN was not found at ${ASCEND_HOME_PATH}."
    echo "Run: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

mkdir -p "${BUILD_PATH}"

cmake -S "${BASE_PATH}" -B "${BUILD_PATH}" \
    -DASCEND_COMPUTE_UNIT="${SOC_VERSION}"

cmake --build "${BUILD_PATH}" \
    --target all binary package install \
    -- -j"${THREADS}"

KERNEL_OBJECT="$(find "${BUILD_PATH}" -path "*op_kernel*binary*" -name "*.o" -print -quit)"
if [[ -z "${KERNEL_OBJECT}" ]]; then
    echo "Build finished, but no kernel object was found."
    exit 1
fi

PACKAGE_PATH="$(find "${BUILD_PATH}" -maxdepth 1 -name "custom_opp_*.run" -print -quit)"
if [[ -z "${PACKAGE_PATH}" ]]; then
    echo "Build finished, but no custom operator package was found."
    exit 1
fi

echo "Build completed successfully."
echo "Kernel object: ${KERNEL_OBJECT}"
echo "Operator package: ${PACKAGE_PATH}"
echo "Install with:"
echo "  bash ${PACKAGE_PATH} --install-path=\${ASCEND_HOME_PATH}/opp"
