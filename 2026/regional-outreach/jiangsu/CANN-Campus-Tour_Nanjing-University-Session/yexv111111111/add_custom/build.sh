#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BUILD_ROOT=${BUILD_ROOT:-"${ROOT_DIR}/build"}
PROJECT_DIR="${BUILD_ROOT}/add_custom_project"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for env_script in \
        "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
        "/usr/local/Ascend/latest/bin/setenv.bash"; do
        if [[ -f "${env_script}" ]]; then
            # shellcheck disable=SC1090
            source "${env_script}"
            break
        fi
    done
fi

if [[ -z "${SOC_VERSION:-}" ]]; then
    SOC_VERSION=$(
        python3 -c "import acl; print(acl.get_soc_name())" 2>/dev/null ||
            true
    )
fi
SOC_VERSION=${SOC_VERSION:-Ascend910B2}
if [[ ! "${SOC_VERSION}" =~ ^[A-Za-z0-9_]+$ ]]; then
    echo "error: SOC_VERSION contains unsupported characters: ${SOC_VERSION}" >&2
    exit 1
fi

if ! command -v msopgen >/dev/null 2>&1; then
    echo "error: msopgen was not found. Source the CANN environment first." >&2
    exit 1
fi

mkdir -p "${BUILD_ROOT}"
build_root_real=$(realpath -m "${BUILD_ROOT}")
project_dir_real=$(realpath -m "${PROJECT_DIR}")
case "${project_dir_real}/" in
    "${build_root_real}/"*) ;;
    *)
        echo "error: generated project path is outside BUILD_ROOT." >&2
        exit 1
        ;;
esac

rm -rf -- "${project_dir_real}"
mkdir -p "${project_dir_real}"

msopgen gen \
    -i "${ROOT_DIR}/add_custom.json" \
    -c "ai_core-${SOC_VERSION}" \
    -lan cpp \
    -out "${project_dir_real}"

cp -f "${ROOT_DIR}/op_host/add_custom.cpp" \
    "${project_dir_real}/op_host/add_custom.cpp"
cp -f "${ROOT_DIR}/op_kernel/add_custom.cpp" \
    "${project_dir_real}/op_kernel/add_custom.cpp"
cp -f "${ROOT_DIR}/op_kernel/add_custom_tiling.h" \
    "${project_dir_real}/op_kernel/add_custom_tiling.h"

soc_config=$(printf '%s' "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')
sed -i "s/\"ascend910b\"/\"${soc_config}\"/" \
    "${project_dir_real}/op_host/add_custom.cpp"

if [[ "${PREPARE_ONLY:-0}" == "1" ]]; then
    echo "Generated project: ${project_dir_real}"
    exit 0
fi

(
    cd "${project_dir_real}"
    bash ./build.sh
)

echo "Custom operator package:"
find "${project_dir_real}/build_out" -maxdepth 1 -name "custom_opp_*.run" -print
