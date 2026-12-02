#!/usr/bin/env bash
# =============================================================================
# add_custom 算子工程构建入口
#
# 用法:
#   ./build.sh                       # Release 构建，默认芯片 Ascend910B1
#   ./build.sh --soc Ascend910B1     # 指定目标芯片型号
#   ./build.sh --clean               # 清理构建目录后重新构建
#   ./build.sh --jobs 8              # 指定并行编译线程数
#   ./build.sh --ascend-home /path/to/ascend-toolkit/latest
#   ./build.sh --help                # 查看帮助
#
# 说明:
#   - 编译需要 CANN 开发包，脚本会尝试自动 source set_env.sh；
#   - 构建产物输出到工程目录下的 build/，不会污染源码目录。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
SOC_VERSION="${ASCEND_SOC_VERSION:-Ascend910B1}"
JOBS="$( (nproc 2>/dev/null || echo 4) )"
CLEAN=0
ASCEND_HOME_ARG=""

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --soc)
            SOC_VERSION="${2:?--soc 需要指定芯片型号，例如 Ascend910B1}"
            shift 2
            ;;
        --jobs|-j)
            JOBS="${2:?--jobs 需要指定并行线程数}"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="${2:?--build-dir 需要指定目录}"
            shift 2
            ;;
        --ascend-home)
            ASCEND_HOME_ARG="${2:?--ascend-home 需要指定 CANN 路径}"
            shift 2
            ;;
        --clean)
            CLEAN=1
            shift
            ;;
        *)
            echo "ERROR: 未知参数 $1（使用 --help 查看用法）" >&2
            exit 1
            ;;
    esac
done

# ------------------------------------------------------------------ 环境准备 --
if [[ -n "${ASCEND_HOME_ARG}" ]]; then
    export ASCEND_HOME_PATH="${ASCEND_HOME_ARG}"
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for setup in /usr/local/Ascend/ascend-toolkit/set_env.sh \
                 /usr/local/Ascend/latest/set_env.sh; do
        if [[ -f "${setup}" ]]; then
            # shellcheck disable=SC1090
            source "${setup}"
            break
        fi
    done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "${ASCEND_HOME_PATH}/include" ]]; then
    echo "ERROR: 未找到 CANN 开发包，请先执行 source set_env.sh 或用 --ascend-home 指定路径" >&2
    exit 1
fi

echo "=============================================================="
echo " add_custom 算子构建"
echo "   CANN 路径 : ${ASCEND_HOME_PATH}"
echo "   目标芯片  : ${SOC_VERSION}"
echo "   构建目录  : ${BUILD_DIR}"
echo "   并行线程  : ${JOBS}"
echo "=============================================================="

if ! command -v cmake >/dev/null 2>&1; then
    echo "ERROR: 未找到 cmake，请先安装 cmake 3.16 及以上版本" >&2
    exit 1
fi

# ------------------------------------------------------------------ 清理目录 --
if [[ "${CLEAN}" -eq 1 && -d "${BUILD_DIR}" ]]; then
    echo "INFO: 清理构建目录 ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi
mkdir -p "${BUILD_DIR}"

# ------------------------------------------------------------------ 配置编译 --
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
      -DASCEND_SOC_VERSION="${SOC_VERSION}"

cmake --build "${BUILD_DIR}" -j "${JOBS}"

echo "--------------------------------------------------------------"
echo "构建完成，产物位于: ${BUILD_DIR}"
find "${BUILD_DIR}" -maxdepth 2 -name 'libadd_custom.so' -o -maxdepth 2 -name 'add_custom.o' 2>/dev/null | sort
echo "--------------------------------------------------------------"
