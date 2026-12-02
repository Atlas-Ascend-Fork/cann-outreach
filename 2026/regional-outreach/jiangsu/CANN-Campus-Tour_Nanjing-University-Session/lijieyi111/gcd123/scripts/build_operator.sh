#!/usr/bin/env bash
#
# Internal build driver.  This script is invoked by CMake (and therefore by
# build.sh).  It uses the CANN-provided msopgen to create a release-matched
# operator project, copies the sources from this repository into it, and runs
# the generated build.
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SOC_VERSION="ascend910b"
WORK_DIR=""
JOBS="$(nproc 2>/dev/null || echo 4)"

usage() {
    cat <<'EOF'
Usage: scripts/build_operator.sh --soc <soc> --work-dir <dir> [--jobs <n>]

This is an internal helper.  Use ./build.sh instead.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            [[ $# -ge 2 ]] || { echo "error: --soc requires a value" >&2; exit 2; }
            SOC_VERSION="$2"
            shift 2
            ;;
        --work-dir)
            [[ $# -ge 2 ]] || { echo "error: --work-dir requires a value" >&2; exit 2; }
            WORK_DIR="$2"
            shift 2
            ;;
        --jobs)
            [[ $# -ge 2 ]] || { echo "error: --jobs requires a value" >&2; exit 2; }
            JOBS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$WORK_DIR" ]]; then
    echo "error: --work-dir is required" >&2
    exit 2
fi
if [[ ! "$SOC_VERSION" =~ ^[A-Za-z0-9_]+$ ]]; then
    echo "error: invalid SoC version: $SOC_VERSION" >&2
    exit 2
fi
if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: --jobs must be a positive integer" >&2
    exit 2
fi

find_msopgen() {
    if command -v msopgen >/dev/null 2>&1; then
        MSOPGEN="$(command -v msopgen)"
        return 0
    fi

    local candidates=()
    if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
        candidates+=("$ASCEND_HOME_PATH")
    fi
    candidates+=(
        "/usr/local/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/latest"
        "/usr/local/Ascend/cann"
        "${HOME}/Ascend/ascend-toolkit/latest"
        "${HOME}/Ascend/latest"
    )

    local prefix env_script
    for prefix in "${candidates[@]}"; do
        [[ -n "$prefix" ]] || continue
        for env_script in "$prefix/set_env.sh" "$prefix/bin/set_env.sh"; do
            if [[ -f "$env_script" ]]; then
                echo "Sourcing CANN environment: $env_script"
                set +u
                # shellcheck disable=SC1090
                source "$env_script"
                set -u
                if command -v msopgen >/dev/null 2>&1; then
                    MSOPGEN="$(command -v msopgen)"
                    return 0
                fi
            fi
        done
    done
    return 1
}

if ! find_msopgen; then
    cat >&2 <<'EOF'
error: msopgen was not found.

Install the CANN toolkit and source its environment first, for example:
    source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
or set ASCEND_HOME_PATH to the toolkit installation directory.
EOF
    exit 1
fi

if [[ ! -f "$ROOT_DIR/scripts/gcd123.json" ]]; then
    echo "error: scripts/gcd123.json is missing" >&2
    exit 1
fi
if [[ ! -d "$ROOT_DIR/op_host" || ! -d "$ROOT_DIR/op_kernel" ]]; then
    echo "error: op_host/ or op_kernel/ is missing" >&2
    exit 1
fi

mkdir -p "$WORK_DIR"
WORK_DIR="$(cd "$WORK_DIR" && pwd -P)"
GEN_DIR="$WORK_DIR/generated_gcd123"
PACKAGE_DIR="$WORK_DIR/package"

# All deletion targets below are fixed descendants of the caller-provided
# work directory.  Refuse to continue if that invariant is ever broken.
case "$GEN_DIR" in
    "$WORK_DIR"/*) ;;
    *) echo "error: unsafe generated directory: $GEN_DIR" >&2; exit 1 ;;
esac
case "$PACKAGE_DIR" in
    "$WORK_DIR"/*) ;;
    *) echo "error: unsafe package directory: $PACKAGE_DIR" >&2; exit 1 ;;
esac

echo "Project root : $ROOT_DIR"
echo "SoC          : $SOC_VERSION"
echo "msopgen      : $MSOPGEN"
echo "Workspace    : $WORK_DIR"

rm -rf -- "$GEN_DIR"
rm -rf -- "$PACKAGE_DIR"

"$MSOPGEN" gen \
    -i "$ROOT_DIR/scripts/gcd123.json" \
    -f tf \
    -c "ai_core-${SOC_VERSION}" \
    -lan cpp \
    -out "$GEN_DIR"

if [[ ! -d "$GEN_DIR/op_host" || ! -d "$GEN_DIR/op_kernel" ]]; then
    echo "error: msopgen did not create the expected op_host/op_kernel directories" >&2
    exit 1
fi

# Replace the generated template sources with this project's implementation.
cp -a "$ROOT_DIR/op_host/." "$GEN_DIR/op_host/"
cp -a "$ROOT_DIR/op_kernel/." "$GEN_DIR/op_kernel/"

echo "Generated project: $GEN_DIR"
echo "Building operator package..."

(
    cd "$GEN_DIR"
    export CMAKE_BUILD_PARALLEL_LEVEL="$JOBS"
    export PYTHONDONTWRITEBYTECODE=1
    bash build.sh
)

PACKAGE_FILE="$(find "$GEN_DIR/build_out" -maxdepth 1 -type f -name '*.run' -print -quit 2>/dev/null || true)"
if [[ -z "$PACKAGE_FILE" ]]; then
    PACKAGE_FILE="$(find "$GEN_DIR" -type f -name '*.run' -print -quit 2>/dev/null || true)"
fi
if [[ -z "$PACKAGE_FILE" ]]; then
    echo "error: the generated build completed but no .run package was found" >&2
    exit 1
fi

mkdir -p "$PACKAGE_DIR"
cp -f -- "$PACKAGE_FILE" "$PACKAGE_DIR/"
chmod +x "$PACKAGE_DIR/$(basename "$PACKAGE_FILE")"

echo
echo "Operator package: $PACKAGE_DIR/$(basename "$PACKAGE_FILE")"
