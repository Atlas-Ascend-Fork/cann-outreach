#!/usr/bin/env bash
# =============================================================================
# atanh 自定义算子工程构建脚本
#   ASCEND_HOME_PATH    CANN 根目录，未设置时默认 /usr/local/Ascend/ascend-toolkit/latest
#   ASCEND_SOC_VERSION  SoC 版本，默认 ascend910b，作为 -DSOC_VERSION 传给 cmake
# 用法: bash build.sh [--clean] [-j<N>] [-h]
# =============================================================================
set -euo pipefail

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
BUILD_DIR="${PROJECT_ROOT}/build"
OUTPUT_DIR="${PROJECT_ROOT}/output"

DEFAULT_ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${DEFAULT_ASCEND_HOME_PATH}}"
SOC_VERSION="${ASCEND_SOC_VERSION:-ascend910b}"

if command -v nproc >/dev/null 2>&1; then
    JOBS=$(nproc)
else
    JOBS=4
fi
if [ "${JOBS}" -gt 8 ]; then
    JOBS=8
fi

usage() {
    cat <<'EOF'
用法: sh build.sh [选项]

环境变量:
  ASCEND_HOME_PATH    CANN 安装根目录（默认 /usr/local/Ascend/ascend-toolkit/latest）
  ASCEND_SOC_VERSION  SoC 版本（默认 ascend910b），作为 -DSOC_VERSION 传给 cmake

选项:
  --clean             删除 build/ 与 output/ 后退出
  -j<N>               并行编译线程数，例如 -j8（默认 min(nproc, 8)）
  -h, --help          显示本帮助

产物: 工程根 output/lib/{libcust_atanh.so, libascendc_atanh_kernels.a}
EOF
}

CLEAN=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --clean)
            CLEAN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -j*)
            JOBS="${1#-j}"
            shift
            if [ -z "${JOBS}" ] && [ "$#" -gt 0 ]; then
                JOBS="$1"
                shift
            fi
            ;;
        *)
            echo "[ERROR] 未知参数: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

case "${JOBS}" in
    ''|*[!0-9]*)
        echo "[ERROR] 无效的并行线程数: ${JOBS}" >&2
        exit 1
        ;;
esac

if [ "${CLEAN}" -eq 1 ]; then
    echo "[INFO] 清理构建产物..."
    rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
    echo "[INFO] 已清理: ${BUILD_DIR}"
    echo "[INFO] 已清理: ${OUTPUT_DIR}"
    exit 0
fi

if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] CANN 根目录不存在: ${ASCEND_HOME_PATH}" >&2
    echo "[ERROR] 请设置环境变量 ASCEND_HOME_PATH（默认值: ${DEFAULT_ASCEND_HOME_PATH}）后重试。" >&2
    exit 1
fi

if [ ! -f "${PROJECT_ROOT}/CMakeLists.txt" ]; then
    echo "[ERROR] 未找到 ${PROJECT_ROOT}/CMakeLists.txt" >&2
    exit 1
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] 未找到 cmake，请先安装 CMake 3.16 及以上版本。" >&2
    exit 1
fi

echo "[INFO] 工程根目录: ${PROJECT_ROOT}"
echo "[INFO] CANN 根目录: ${ASCEND_HOME_PATH}"
echo "[INFO] SoC 版本   : ${SOC_VERSION}"
echo "[INFO] 构建目录   : ${BUILD_DIR}"
echo "[INFO] 产物目录   : ${OUTPUT_DIR}"
echo "[INFO] 并行线程数 : ${JOBS}"

mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"

cd "${BUILD_DIR}"
cmake -DASCEND_HOME="${ASCEND_HOME_PATH}" \
      -DSOC_VERSION="${SOC_VERSION}" \
      -DCMAKE_INSTALL_PREFIX="${OUTPUT_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      "${PROJECT_ROOT}"

cmake --build . -j "${JOBS}"
cmake --install .

echo "[INFO] 构建成功，产物已输出到 ${OUTPUT_DIR}"
ls -l "${OUTPUT_DIR}"
