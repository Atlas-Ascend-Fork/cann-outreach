#!/usr/bin/env bash
#
# Build entry for the add_custom Ascend C operator project.
# This script only compiles the sources; it does not run the operator.
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
DEFAULT_SOC="Ascend910B1"

SOC_VERSION="${SOC_VERSION:-}"
JOBS=""
CLEAN_ONLY=0

die() {
    echo "error: $*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage: bash build.sh [options]

Options:
  -s, --soc <soc>    Target AI processor, e.g. Ascend910B1 (default: auto-detect,
                     then Ascend910B1).
  -j, --jobs <n>     Parallel build jobs (default: nproc).
  -c, --clean        Remove build/ and exit.
  -h, --help         Show this help.

Environment:
  ASCEND_HOME_PATH   CANN toolkit root. If unset, common installation paths
                     are checked.
  SOC_VERSION        Same as --soc; --soc takes precedence.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--soc)
            [[ $# -ge 2 ]] || die "$1 requires a value"
            SOC_VERSION="$2"
            shift 2
            ;;
        -j|--jobs)
            [[ $# -ge 2 ]] || die "$1 requires a value"
            JOBS="$2"
            shift 2
            ;;
        -c|--clean)
            CLEAN_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (use --help)"
            ;;
    esac
done

[[ -f "${ROOT_DIR}/CMakeLists.txt" ]] || die "CMakeLists.txt is missing"
[[ -d "${ROOT_DIR}/op_host" ]] || die "op_host/ is missing"
[[ -d "${ROOT_DIR}/op_kernel" ]] || die "op_kernel/ is missing"

if [[ "${CLEAN_ONLY}" -eq 1 ]]; then
    echo "Removing ${BUILD_DIR}"
    rm -rf -- "${BUILD_DIR}"
    exit 0
fi

resolve_cann() {
    if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
        printf '%s\n' "${ASCEND_HOME_PATH}"
        return 0
    fi
    local candidate
    for candidate in \
        "/usr/local/Ascend/ascend-toolkit/latest" \
        "${HOME}/Ascend/ascend-toolkit/latest" \
        "/usr/local/Ascend/latest"; do
        if [[ -d "${candidate}/include" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    return 1
}

detect_soc() {
    command -v npu-smi >/dev/null 2>&1 || return 1
    local chip
    chip="$(npu-smi info 2>/dev/null | awk -F: '
        /Chip Name/ {
            gsub(/^[ \t]+|[ \t]+$/, "", $2);
            split($2, fields, " ");
            print fields[1];
            exit;
        }')"
    [[ -n "${chip}" ]] || return 1
    if [[ "${chip}" == Ascend* ]]; then
        printf '%s\n' "${chip}"
    else
        printf 'Ascend%s\n' "${chip}"
    fi
}

CANN_ROOT="$(resolve_cann || true)"
[[ -n "${CANN_ROOT}" ]] || die "CANN toolkit not found; set ASCEND_HOME_PATH"
[[ -d "${CANN_ROOT}/include" ]] || die "invalid CANN root: ${CANN_ROOT}"

found_cmake=""
for candidate in \
    "${CANN_ROOT}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake" \
    "${CANN_ROOT}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake" \
    "${CANN_ROOT}/ascendc_devkit/tikcpp/samples/cmake/ascendc.cmake"; do
    if [[ -f "${candidate}" ]]; then
        found_cmake="${candidate}"
        break
    fi
done
[[ -n "${found_cmake}" ]] || die "ascendc.cmake not found under ${CANN_ROOT}"

if [[ -z "${SOC_VERSION}" ]]; then
    SOC_VERSION="$(detect_soc || true)"
fi
SOC_VERSION="${SOC_VERSION:-${DEFAULT_SOC}}"

if [[ -z "${JOBS}" ]]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    else
        JOBS=4
    fi
fi
[[ "${JOBS}" =~ ^[1-9][0-9]*$ ]] || die "invalid job count: ${JOBS}"

command -v cmake >/dev/null 2>&1 || die "cmake is not installed or not in PATH"

echo "Project      : ${ROOT_DIR}"
echo "CANN toolkit : ${CANN_ROOT}"
echo "SOC_VERSION  : ${SOC_VERSION}"
echo "Build dir    : ${BUILD_DIR}"
echo "Jobs         : ${JOBS}"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH="${CANN_ROOT}" \
    -DSOC_VERSION="${SOC_VERSION}"

cmake --build "${BUILD_DIR}" --parallel "${JOBS}"

echo
echo "Build finished."
echo "  Host library  : ${BUILD_DIR}/out/libadd_custom_host.so"
echo "  Kernel library: ${BUILD_DIR}/out/libadd_custom_kernel.a"
echo "Generated build files are not part of the deliverable; use './build.sh --clean'."
