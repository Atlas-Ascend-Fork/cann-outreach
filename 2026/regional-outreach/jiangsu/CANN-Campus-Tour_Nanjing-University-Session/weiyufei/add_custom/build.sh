#!/bin/bash
# =============================================================================
# add_custom 算子工程构建入口
#
# 用法:
#   bash build.sh                          # 默认 ascend910b, CANN 路径自动探测
#   bash build.sh --soc ascend310p         # 指定目标 SoC
#   bash build.sh --cann /path/to/cann     # 指定 CANN 安装路径
#   bash build.sh --jobs 8                 # 指定编译并行度
#   bash build.sh clean                   # 仅清理构建目录
#
# 环境变量:
#   ASCEND_HOME_PATH   CANN 安装路径（未传 --cann 时使用）
#   SOC_VERSION        目标 SoC（未传 --soc 时使用, 默认 ascend910b）
#
# 构建产物（需 CANN 开发环境）:
#   build/op_host/libadd_custom_host.so   Host 侧算子注册 / tiling 库
#   build/op_kernel/kimpl/<soc>/add_custom.o   AI Core 算子二进制
# 无 CANN 环境时自动降级为源文件语法检查。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
SOC_VERSION="${SOC_VERSION:-ascend910b}"
CANN_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
JOB_NUM="${JOB_NUM:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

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
        clean)
            rm -rf "${BUILD_DIR}"
            echo "[build] removed ${BUILD_DIR}"
            exit 0
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[build] unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# --- CANN 环境 ---------------------------------------------------------------
if [[ -f "${CANN_PATH}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CANN_PATH}/set_env.sh"
    echo "[build] CANN environment : ${CANN_PATH}"
else
    echo "[build] WARNING: CANN set_env.sh not found under ${CANN_PATH};"
    echo "[build]          falling back to syntax-check mode (no binary)."
fi

# --- 构建 ----------------------------------------------------------------------
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_COMPUTE_UNIT="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}"

cmake --build . --parallel "${JOB_NUM}"

echo "[build] done. artifacts under: ${BUILD_DIR}"
if [[ -f "${CANN_PATH}/set_env.sh" ]]; then
    ls -l "${BUILD_DIR}/op_host" "${BUILD_DIR}/op_kernel/kimpl/${SOC_VERSION}" 2>/dev/null || true
fi