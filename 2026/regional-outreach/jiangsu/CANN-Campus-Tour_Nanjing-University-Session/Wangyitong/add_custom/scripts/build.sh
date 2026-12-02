#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/build.sh [--soc ascend910b] [--cann /path/to/ascend-toolkit/latest] [--jobs 8]

Environment:
  ASCEND_HOME_PATH   CANN installation path. Used when --cann is omitted.
  SOC_VERSION        SoC name. Used when --soc is omitted. Default: ascend910b.
EOF
}

SOC_VERSION="${SOC_VERSION:-ascend910b}"
CANN_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
JOB_NUM="${JOB_NUM:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            SOC_VERSION="$2"
            shift 2
            ;;
        --cann)
            CANN_PATH="$2"
            shift 2
            ;;
        --jobs)
            JOB_NUM="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${ROOT_DIR}/build"
GEN_ROOT="${BUILD_ROOT}/generated"

if [[ ! -f "${CANN_PATH}/set_env.sh" ]]; then
    echo "CANN set_env.sh was not found under: ${CANN_PATH}" >&2
    exit 1
fi

# shellcheck disable=SC1090
set +u
source "${CANN_PATH}/set_env.sh"
set -u

MSOPGEN_BIN="$(command -v msopgen || true)"
if [[ -z "${MSOPGEN_BIN}" ]]; then
    MSOPGEN_BIN="$(find "${CANN_PATH}" -type f -name msopgen -perm -u+x -print -quit)"
fi
if [[ -z "${MSOPGEN_BIN}" ]]; then
    echo "msopgen was not found. Install CANN development tools first." >&2
    exit 1
fi

mkdir -p "${GEN_ROOT}"

echo "[1/4] Generating the CANN custom-operator build project"
"${MSOPGEN_BIN}" gen \
    -i "${ROOT_DIR}/add_custom.json" \
    -f ONNX \
    -c "ai_core-${SOC_VERSION}" \
    -lan cpp \
    -out "${GEN_ROOT}"

PROJECT_DIR="$(
    find "${GEN_ROOT}" -type f -name CMakeLists.txt -printf '%h\n' -quit
)"
if [[ -z "${PROJECT_DIR}" ]]; then
    echo "The generated CMakeLists.txt was not found under: ${GEN_ROOT}" >&2
    exit 1
fi

echo "[2/4] Installing add_custom sources into: ${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/op_host" "${PROJECT_DIR}/op_kernel"
cp "${ROOT_DIR}/op_host/add_custom.cpp" "${PROJECT_DIR}/op_host/add_custom.cpp"
cp "${ROOT_DIR}/op_host/add_custom_tiling.h" "${PROJECT_DIR}/op_host/add_custom_tiling.h"
cp "${ROOT_DIR}/op_host/add_custom_tiling.h" "${PROJECT_DIR}/op_kernel/add_custom_tiling.h"
cp "${ROOT_DIR}/op_kernel/add_custom.cpp" "${PROJECT_DIR}/op_kernel/add_custom.cpp"

CMAKE_DIR="${PROJECT_DIR}/build"
echo "[3/4] Configuring with CMake"
cmake \
    -S "${PROJECT_DIR}" \
    -B "${CMAKE_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
    -DCMAKE_BUILD_TYPE=Release

echo "[4/4] Building add_custom"
cmake --build "${CMAKE_DIR}" --parallel "${JOB_NUM}"

echo "Build finished. Generated project: ${PROJECT_DIR}"
