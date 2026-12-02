#!/usr/bin/env bash
# ------------------------------------------------------------------------------
# Build entry for the AddCustom Ascend C operator.
#
# Usage:
#   bash build.sh                 # build and package for ascend910b
#   bash build.sh clean           # remove build/
#   ASCEND_COMPUTE_UNIT=ascend310p bash build.sh
#
# Environment:
#   ASCEND_HOME_PATH   CANN installation root. Default:
#                      /usr/local/Ascend/ascend-toolkit/latest
#   ASCEND_COMPUTE_UNIT  Target SoC. Default: ascend910b
#   JOBS               Parallel build jobs. Default: nproc
# ------------------------------------------------------------------------------
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

if [[ "${1:-}" == "clean" ]]; then
    rm -rf "${BUILD_DIR}"
    echo "[add_custom] removed ${BUILD_DIR}"
    exit 0
fi

JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${ASCEND_INSTALL_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
ASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT:-ascend910b}"

if [[ ! -d "${ASCEND_HOME_PATH}" ]]; then
    echo "[add_custom][ERROR] CANN installation not found: ${ASCEND_HOME_PATH}" >&2
    echo "Set ASCEND_HOME_PATH to the directory containing bin/setenv.bash." >&2
    exit 1
fi

if [[ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]]; then
    # setenv.bash is not written for "set -u"; restore strict mode afterwards.
    set +u
    # shellcheck disable=SC1090
    source "${ASCEND_HOME_PATH}/bin/setenv.bash"
    set -u
fi

ASCEND_CMAKE_DIR="${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
if [[ ! -d "${ASCEND_CMAKE_DIR}" ]]; then
    echo "[add_custom][ERROR] Ascend C CMake package not found: ${ASCEND_CMAKE_DIR}" >&2
    echo "CANN 8.3.RC1 or later is required." >&2
    exit 1
fi

echo "[add_custom] CANN       : ${ASCEND_HOME_PATH}"
echo "[add_custom] SoC        : ${ASCEND_COMPUTE_UNIT}"
echo "[add_custom] build dir  : ${BUILD_DIR}"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT}" \
    -Dvendor_name="customize" \
    -DCMAKE_PREFIX_PATH="${ASCEND_CMAKE_DIR}"

# "binary" compiles the device kernel, "package" creates the installable
# custom_opp_<os>_<arch>.run package.
cmake --build "${BUILD_DIR}" --target binary -j "${JOBS}"
cmake --build "${BUILD_DIR}" --target package -j "${JOBS}"

PACKAGE="$(find "${BUILD_DIR}" -type f -name '*.run' | head -n 1 || true)"
if [[ -n "${PACKAGE}" ]]; then
    echo "[add_custom] package generated: ${PACKAGE}"
else
    echo "[add_custom][WARN] package target completed but no .run file was found under ${BUILD_DIR}" >&2
fi
