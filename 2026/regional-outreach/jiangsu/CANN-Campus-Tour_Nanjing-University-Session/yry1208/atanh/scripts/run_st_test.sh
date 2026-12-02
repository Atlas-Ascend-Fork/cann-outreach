#!/usr/bin/env bash
#
# On-device validation with the official msOpST tool.
#
# msopst create parses op_host/add_custom.cpp and generates a system-test case;
# msopst run compiles and executes that case on the selected Ascend device.
# All generated files stay below <project>/build/st.
#
set -euo pipefail

trap 'echo "[add_custom][ST] failed at line ${LINENO}" >&2' ERR

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)"
ST_DIR="${PROJECT_ROOT}/build/st"

SOC_VERSION="${SOC_VERSION:-}"
CANN_HOME="${ASCEND_HOME_PATH:-}"

usage() {
    cat <<'EOF'
Usage: bash scripts/run_st_test.sh --soc <Ascend chip> [options]

Options:
  --soc <name>         msOpST chip name, for example Ascend910B1, Ascend910B2 or
                       Ascend310B1. This is usually the value reported by
                       npu-smi info prefixed with "Ascend".
  --cann-home <path>   CANN installation directory. Defaults to ASCEND_HOME_PATH,
                       or a standard location discovered automatically.
  -h, --help           Show this help.

Prerequisites:
  * A CANN installation that provides msopst.
  * A working Ascend driver and an available NPU.
  * CANN environment variables available (the script sources setenv/set_env).

Example:
  bash scripts/run_st_test.sh --soc Ascend910B1
EOF
}

die() {
    echo "[add_custom][ST] ERROR: $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            [[ $# -ge 2 ]] || die "--soc requires a value"
            SOC_VERSION="$2"
            shift 2
            ;;
        --soc=*)
            SOC_VERSION="${1#*=}"
            shift
            ;;
        --cann-home)
            [[ $# -ge 2 ]] || die "--cann-home requires a value"
            CANN_HOME="$2"
            shift 2
            ;;
        --cann-home=*)
            CANN_HOME="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option: $1 (use --help for usage)"
            ;;
    esac
done

[[ -n "${SOC_VERSION}" ]] || die "missing --soc (for example: --soc Ascend910B1)"

if [[ -z "${CANN_HOME}" ]]; then
    candidates=(
        "${HOME}/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/cann"
        "/usr/local/Ascend/latest"
    )
    for candidate in "${candidates[@]}"; do
        if [[ -d "${candidate}" ]]; then
            CANN_HOME="${candidate}"
            break
        fi
    done
fi

[[ -n "${CANN_HOME}" ]] || die "CANN was not found. Set ASCEND_HOME_PATH or pass --cann-home."
[[ -d "${CANN_HOME}" ]] || die "CANN path does not exist: ${CANN_HOME}"

if [[ -f "${CANN_HOME}/bin/setenv.bash" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "${CANN_HOME}/bin/setenv.bash"
    set -u
elif [[ -f "${CANN_HOME}/set_env.sh" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "${CANN_HOME}/set_env.sh"
    set -u
elif [[ -f "${CANN_HOME}/bin/set_env.sh" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "${CANN_HOME}/bin/set_env.sh"
    set -u
fi
export ASCEND_HOME_PATH="${CANN_HOME}"

command -v msopst >/dev/null 2>&1 || die "msopst is not in PATH. Check the CANN installation/setup script."
[[ -f "${PROJECT_ROOT}/op_host/add_custom.cpp" ]] || die "missing op_host/add_custom.cpp"

# Fixed, resolved path under the project; remove only this generated ST workspace.
[[ "${ST_DIR}" == "${PROJECT_ROOT}/build/st" ]] || die "unexpected ST path: ${ST_DIR}"
rm -rf -- "${ST_DIR}"
mkdir -p "${ST_DIR}"

echo "[add_custom][ST] project : ${PROJECT_ROOT}"
echo "[add_custom][ST] chip    : ${SOC_VERSION}"
echo "[add_custom][ST] workdir : ${ST_DIR}"
echo "[add_custom][ST] step 1/2: generate ST cases"

msopst create -i "${PROJECT_ROOT}/op_host/add_custom.cpp" -out "${ST_DIR}"

mapfile -t case_files < <(
    find "${ST_DIR}" -type f -iname '*case*.json' -printf '%T@ %p\n' 2>/dev/null \
        | sort -nr \
        | cut -d' ' -f2-
)
if ((${#case_files[@]} == 0)); then
    # Older/newer msOpST releases may use a different file naming convention.
    mapfile -t case_files < <(
        find "${ST_DIR}" -type f -name '*.json' -printf '%T@ %p\n' 2>/dev/null \
            | sort -nr \
            | cut -d' ' -f2-
    )
fi
((${#case_files[@]} > 0)) || die "msopst create produced no .json test case under ${ST_DIR}"
CASE_FILE="${case_files[0]}"

echo "[add_custom][ST] case    : ${CASE_FILE}"
echo "[add_custom][ST] step 2/2: run ST case on device"

msopst run -i "${CASE_FILE}" -soc "${SOC_VERSION}" -out "${ST_DIR}/out"

echo
echo "[add_custom][ST] PASS: msOpST completed."
echo "[add_custom][ST] Generated test artifacts: ${ST_DIR}"
