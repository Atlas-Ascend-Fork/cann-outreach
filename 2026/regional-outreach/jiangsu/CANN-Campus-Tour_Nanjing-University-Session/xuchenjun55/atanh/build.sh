#!/bin/bash
# Build entry for the Atanh custom operator. Creates build_out/ under the project root
# (compile artifacts are generated only when this script is run; do not commit them).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build_out}"
SOC_SERIES="${SOC_SERIES:-${ASCEND_SOC_SERIES:-ascend910b}}"
VENDOR_NAME="${VENDOR_NAME:-customize}"
TARGET="package"
JOBS="${JOBS:-}"

if [[ -z "${JOBS}" ]]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    else
        JOBS=8
    fi
fi

usage() {
    cat <<EOF
Usage: ./build.sh [clean] [package|binary] [ascend910b|ascend310p|...]

Environment:
  ASCEND_HOME_PATH / ASCEND_CANN_PACKAGE_PATH / ASCEND_TOOLKIT_HOME
      CANN toolkit root. If unset, common install paths are tried.
  SOC_SERIES / ASCEND_SOC_SERIES
      Build target, default: ascend910b. Must match AICore().AddConfig in op_host.
  BUILD_DIR
      CMake binary directory, default: <project>/build_out
  VENDOR_NAME
      Operator package vendor, default: customize
  JOBS
      Parallel build jobs, default: nproc

Examples:
  source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
  ./build.sh
  SOC_SERIES=ascend310p ./build.sh
  ./build.sh ascend310p
  ./build.sh clean
EOF
}

for arg in "$@"; do
    case "${arg}" in
        -h|--help|help)
            usage
            exit 0
            ;;
        clean)
            rm -rf "${BUILD_DIR}"
            echo "Removed ${BUILD_DIR}"
            exit 0
            ;;
        package|binary)
            TARGET="${arg}"
            ;;
        ascend*|Ascend*|ASCEND*)
            SOC_SERIES="${arg}"
            ;;
        *)
            echo "Unknown argument: ${arg}" >&2
            usage >&2
            exit 1
            ;;
    esac
done

resolve_cann_path() {
    local candidate
    for candidate in \
        "${ASCEND_HOME_PATH:-}" \
        "${ASCEND_CANN_PACKAGE_PATH:-}" \
        "${ASCEND_TOOLKIT_HOME:-}" \
        "/usr/local/Ascend/ascend-toolkit/latest" \
        "/usr/local/Ascend/cann" \
        "${HOME}/Ascend/ascend-toolkit/latest"
    do
        if [[ -n "${candidate}" && -d "${candidate}" ]]; then
            echo "${candidate}"
            return 0
        fi
    done
    return 1
}

CANN_PATH="$(resolve_cann_path)" || {
    echo "ERROR: CANN toolkit not found. Source set_env.sh or set ASCEND_HOME_PATH." >&2
    exit 1
}

if [[ -z "${ASCEND_HOME_PATH:-}" && -f "${CANN_PATH}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CANN_PATH}/set_env.sh"
    CANN_PATH="$(resolve_cann_path)" || CANN_PATH="${CANN_PATH}"
fi

echo "CANN path     : ${CANN_PATH}"
echo "SOC_SERIES    : ${SOC_SERIES}"
echo "BUILD_DIR     : ${BUILD_DIR}"
echo "TARGET        : ${TARGET}"

mkdir -p "${BUILD_DIR}"

cmake -S "${ROOT}" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
    -DASCEND_SOC_SERIES="${SOC_SERIES}" \
    -Dvendor_name="${VENDOR_NAME}"

if [[ "${TARGET}" == "package" ]]; then
    cmake --build "${BUILD_DIR}" --target binary --parallel "${JOBS}"
    cmake --build "${BUILD_DIR}" --target package --parallel "${JOBS}"
else
    cmake --build "${BUILD_DIR}" --target "${TARGET}" --parallel "${JOBS}"
fi

echo "Build finished. Install package (if generated):"
ls -1 "${BUILD_DIR}"/custom_opp_*.run 2>/dev/null || echo "  (no custom_opp_*.run in ${BUILD_DIR} yet)"
