#!/usr/bin/env bash
set -euo pipefail

SOC_VERSION="Ascend910B1"
while [[ $# -gt 0 ]]; do
    case "$1" in
        -v|--soc-version)
            SOC_VERSION="$2"
            shift 2
            ;;
        *)
            echo "[ERROR] Unknown option: $1"
            exit 1
            ;;
    esac
done

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for candidate in "$HOME/Ascend/ascend-toolkit/latest" "/usr/local/Ascend/ascend-toolkit/latest"; do
        if [[ -d "$candidate" ]]; then
            ASCEND_HOME_PATH="$candidate"
            break
        fi
    done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "[ERROR] ASCEND_HOME_PATH is not set and no CANN toolkit was found."
    exit 1
fi

source "${ASCEND_HOME_PATH}/bin/setenv.bash"
export ASCEND_HOME_PATH

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build_out"
FRAMEWORK_DIR="${BUILD_DIR}/framework"

mkdir -p "${BUILD_DIR}"
rm -rf "${FRAMEWORK_DIR}"

msopgen gen -i "${ROOT_DIR}/scripts/gcd123.json" \
    -c "ai_core-${SOC_VERSION,,}" -lan cpp -out "${FRAMEWORK_DIR}"

cp -f "${ROOT_DIR}"/op_host/* "${FRAMEWORK_DIR}/op_host/"
cp -f "${ROOT_DIR}"/op_kernel/* "${FRAMEWORK_DIR}/op_kernel/"
rm -f "${FRAMEWORK_DIR}/op_kernel/"*_tiling.h
cp -f "${ROOT_DIR}/CMakeLists.txt" "${FRAMEWORK_DIR}/CMakeLists.txt"

(cd "${FRAMEWORK_DIR}" && bash ./build.sh)
