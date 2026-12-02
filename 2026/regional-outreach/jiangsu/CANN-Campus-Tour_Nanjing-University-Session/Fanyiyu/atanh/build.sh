#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

if [[ -z "${ASCEND_HOME_PATH:-}" && -f /usr/local/Ascend/cann/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/cann/set_env.sh
fi

if [[ -z "${ASCEND_HOME_PATH:-}" && -z "${ASCEND_OPP_PATH:-}" ]]; then
    echo "CANN environment is not initialized. Source set_env.sh first." >&2
    exit 1
fi

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES:-ascend910b}"
cmake --build "${BUILD_DIR}" --target binary package --parallel "${BUILD_JOBS:-8}"
