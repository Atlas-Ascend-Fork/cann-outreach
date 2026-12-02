#!/usr/bin/env bash
# =============================================================================
# build.sh — build the add_custom Ascend C operator
#
# Usage:
#   bash build.sh [OUTPUT_DIR]
#
# Requires the Ascend CANN toolkit. Point ASCEND_HOME (or ASCEND_HOME_PATH) at
# the toolkit root, e.g.:
#   export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest
#
# Output: <OUTPUT_DIR>/add_custom.o (kernel) and add_custom_tiling.o (tiling)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/build}"

# ---------------------------------------------------------------------------
# 1. Locate the CANN toolkit
# ---------------------------------------------------------------------------
ASCEND_HOME="${ASCEND_HOME_PATH:-${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"
if [[ ! -d "${ASCEND_HOME}" ]]; then
    echo "ERROR: CANN toolkit not found at '${ASCEND_HOME}'." >&2
    echo "       export ASCEND_HOME=<toolkit root> and re-run." >&2
    exit 1
fi
echo "[build] ASCEND_HOME = ${ASCEND_HOME}"

# ---------------------------------------------------------------------------
# 2. Load the CANN environment (PATH, libs)
# ---------------------------------------------------------------------------
if [[ -f "${ASCEND_HOME}/bin/setenv.sh" ]]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME}/bin/setenv.sh"
fi

# ---------------------------------------------------------------------------
# 3. Locate the AI-core cross-compiler (aarch64)
# ---------------------------------------------------------------------------
CXX_COMPILER=""
for cand in \
    "aarch64-linux-ohos-g++" \
    "aarch64-linux-gnu-g++" \
    "${ASCEND_HOME}/tools/ccec_compiler/aarch64-linux-ohos/bin/aarch64-linux-ohos-g++" \
    "${ASCEND_HOME}/tools/ccec_compiler/bin/aarch64-linux-ohos-g++"; do
    if command -v "${cand}" >/dev/null 2>&1 || [[ -x "${cand}" ]]; then
        CXX_COMPILER="${cand}"
        break
    fi
done
if [[ -z "${CXX_COMPILER}" ]]; then
    echo "ERROR: could not find the aarch64 AI-core cross-compiler." >&2
    echo "       Source setenv.sh from your CANN toolkit, or set ASCEND_HOME." >&2
    exit 1
fi
echo "[build] CXX compiler = ${CXX_COMPILER}"

# ---------------------------------------------------------------------------
# 4. Compile
# ---------------------------------------------------------------------------
mkdir -p "${OUT_DIR}"
SRC="${SCRIPT_DIR}/Kernels/add_custom"

CXXFLAGS="-std=c++17 -O2 -fPIC"
INCLUDES="-I${ASCEND_HOME}/include -I${SRC}"

echo "[build] compiling kernel ..."
${CXX_COMPILER} ${CXXFLAGS} ${INCLUDES} -c "${SRC}/add_custom.cpp" \
    -o "${OUT_DIR}/add_custom.o"

echo "[build] compiling tiling ..."
${CXX_COMPILER} ${CXXFLAGS} ${INCLUDES} -c "${SRC}/add_custom_tiling.cpp" \
    -o "${OUT_DIR}/add_custom_tiling.o"

echo "[build] done. Artifacts in ${OUT_DIR}:"
ls -l "${OUT_DIR}"/add_custom*.o
