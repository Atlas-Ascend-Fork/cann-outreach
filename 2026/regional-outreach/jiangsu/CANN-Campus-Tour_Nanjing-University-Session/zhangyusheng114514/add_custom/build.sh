#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# add_custom 构建入口。
#
# 用法：
#   bash build.sh [--soc Ascend910B1] [--build-dir build]
#
# 环境变量：
#   ASCEND_HOME_PATH / ASCEND_CANN_PACKAGE_PATH   CANN 安装目录
#   SOC_VERSION                                   目标 SoC（默认 Ascend910B1）
#   BUILD_DIR                                     构建目录（默认 <project>/build）
#   BUILD_JOBS                                    并行编译任务数
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOC_VERSION="${SOC_VERSION:-Ascend910B1}"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"

usage() {
    cat <<'EOF'
Usage: bash build.sh [--soc <soc_version>] [--build-dir <directory>]

Options:
  --soc <soc_version>   Target SoC, default Ascend910B1
  --build-dir <dir>     Build directory, default <project>/build
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] --soc requires a value" >&2
                exit 1
            fi
            SOC_VERSION="$2"
            shift 2
            ;;
        --soc=*)
            SOC_VERSION="${1#*=}"
            shift
            ;;
        --build-dir)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] --build-dir requires a value" >&2
                exit 1
            fi
            BUILD_DIR="$2"
            shift 2
            ;;
        --build-dir=*)
            BUILD_DIR="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

CANN_PATH="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"

if [[ ! -d "${CANN_PATH}" ]]; then
    echo "[ERROR] CANN Toolkit not found at '${CANN_PATH}'." >&2
    echo "        Source the CANN environment first, e.g.:" >&2
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
    exit 1
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] cmake was not found in PATH (CMake >= 3.16 is required)." >&2
    exit 1
fi

if [[ -z "${BUILD_JOBS:-}" ]]; then
    BUILD_JOBS="$(nproc 2>/dev/null || echo 4)"
fi

echo "[INFO] project       : ${SCRIPT_DIR}"
echo "[INFO] CANN          : ${CANN_PATH}"
echo "[INFO] SOC_VERSION   : ${SOC_VERSION}"
echo "[INFO] build dir     : ${BUILD_DIR}"
echo "[INFO] parallel jobs : ${BUILD_JOBS}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}"

cmake --build "${BUILD_DIR}" --parallel "${BUILD_JOBS}"

echo "[INFO] build succeeded: ${BUILD_DIR}/add_custom"
