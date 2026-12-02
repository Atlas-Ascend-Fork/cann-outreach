#!/usr/bin/env bash
# =============================================================================
# add_custom operator build entry.
#
# Usage:
#   ./build.sh                      # configure + build + package
#   ./build.sh -s ascend910b        # explicit target SOC series
#   ./build.sh -c                   # clean the build directory
#
# Output: build/*.run  (self-contained operator installer)
# =============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
SOC_SERIES="ascend910b"
CLEAN_ONLY=0
CMAKE_PARALLEL=8

usage() {
    echo "Usage: $0 [-s <soc_series>] [-p <parallel>] [-c] [-h]"
    echo "  -s <soc_series>   target AI processor series (default: ascend910b)"
    echo "  -p <parallel>     cmake --build parallelism (default: 8)"
    echo "  -c                clean the build directory and exit"
    echo "  -h                show this help"
}

while getopts ":s:p:ch" opt; do
    case "${opt}" in
        s) SOC_SERIES="${OPTARG}" ;;
        p) CMAKE_PARALLEL="${OPTARG}" ;;
        c) CLEAN_ONLY=1 ;;
        h) usage; exit 0 ;;
        *) echo "unknown option: -${opt}" >&2; usage; exit 1 ;;
    esac
done

if [ "${CLEAN_ONLY}" -eq 1 ]; then
    rm -rf "${BUILD_DIR}"
    echo "[build.sh] cleaned ${BUILD_DIR}"
    exit 0
fi

# ---- 1. Locate and source the CANN environment (set_env.bash) ---------------
need_source_env() {
    if [ -n "${ASC_HOME_PATH:-}" ]; then
        return 1
    fi
    local candidates=()
    [ -n "${ASCEND_HOME_PATH:-}" ] && candidates+=("${ASCEND_HOME_PATH}")
    candidates+=("/usr/local/Ascend/ascend-toolkit/latest"
                 "/usr/local/Ascend/ascend-toolkit"
                 "/usr/local/Ascend/cann-8.0.1"
                 "/usr/local/Ascend/cann-8.0.0")
    for c in "${candidates[@]}"; do
        if [ -f "${c}/set_env.bash" ]; then
            echo "[build.sh] sourcing CANN environment: ${c}/set_env.bash"
            # shellcheck disable=SC1090
            source "${c}/set_env.bash"
            return 0
        fi
    done
    return 1
}

if ! need_source_env; then
    echo "[build.sh] ERROR: cannot locate CANN set_env.bash." >&2
    echo "[build.sh] Set ASCEND_HOME_PATH or ASC_HOME_PATH to your CANN install dir, e.g.:" >&2
    echo "[build.sh]   export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest" >&2
    exit 1
fi

echo "[build.sh] target SOC series : ${SOC_SERIES}"
echo "[build.sh] build directory   : ${BUILD_DIR}"

# ---- 2. Configure -----------------------------------------------------------
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_SOC_SERIES="${SOC_SERIES}"

# ---- 3. Build + package -----------------------------------------------------
cmake --build "${BUILD_DIR}" --target binary package --parallel "${CMAKE_PARALLEL}"

echo "[build.sh] build finished."
echo "[build.sh] installer (.run) under: ${BUILD_DIR}"
ls -lh "${BUILD_DIR}"/*.run 2>/dev/null || true
echo ""
echo "Next steps:"
echo "  1. Install:   ./build/<package>.run --install-path=\${HOME}/"
echo "  2. Env:       source \${HOME}/vendors/customize/bin/set_env.bash"
echo "  3. Verify:    bash scripts/run_verify.sh"
