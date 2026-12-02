#!/bin/bash
# =============================================================================
# add_custom 自定义算子构建脚本（构建入口）
#
# 用法：
#   bash build.sh                      # 构建（默认AI处理器：ascend910b）
#   bash build.sh --soc=ascend910b     # 指定AI处理器型号
#   bash build.sh -j8                  # 指定并行编译线程数
#   bash build.sh --make_clean         # 清理构建产物
# =============================================================================

set -e

# 工程根目录（本脚本所在目录）
export BASE_PATH=$(cd "$(dirname "$0")" && pwd)
export BUILD_PATH="${BASE_PATH}/build"

# 默认并行编译线程数（最多8核）
CORE_NUMS=$(nproc 2>/dev/null || echo 4)
if [ ${CORE_NUMS} -gt 8 ]; then
    CORE_NUMS=8
fi

usage() {
    echo "Build script for add_custom custom operator"
    echo "Usage: bash build.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -h, --help         显示本帮助信息"
    echo "  -j[n]              编译线程数，默认 ${CORE_NUMS}"
    echo "  --soc=<soc>        AI处理器型号，默认 ascend910b，例如 --soc=ascend910b"
    echo "  --make_clean       清理构建产物"
    echo ""
    echo "Examples:"
    echo "  bash build.sh                       # 使用默认参数构建"
    echo "  bash build.sh --soc=ascend910b -j8  # 指定8线程构建"
}

THREAD_NUM=${CORE_NUMS}
COMPUTE_UNIT="ascend910b"
ENABLE_CLEAN=FALSE

while [[ $# -gt 0 ]]; do
    case "$1" in
    -h|--help)
        usage
        exit 0
        ;;
    -j*)
        THREAD_NUM="${1#-j}"
        if [ -z "${THREAD_NUM}" ]; then
            THREAD_NUM=${CORE_NUMS}
        fi
        shift
        ;;
    --soc=*)
        COMPUTE_UNIT="${1#*=}"
        shift
        ;;
    --make_clean)
        ENABLE_CLEAN=TRUE
        shift
        ;;
    -*)
        echo "[ERROR] Invalid option: $1"
        usage
        exit 1
        ;;
    *)
        echo "[ERROR] Unexpected argument: $1"
        usage
        exit 1
        ;;
    esac
done

# 清理构建产物
if [ "${ENABLE_CLEAN}" = "TRUE" ]; then
    rm -rf "${BUILD_PATH}"
    echo "[INFO] Build artifacts cleaned: ${BUILD_PATH}"
    exit 0
fi

# 定位 CANN 安装目录（优先级：ASCEND_HOME_PATH > ASCEND_HOME > 默认路径）
if [ -n "${ASCEND_HOME_PATH}" ]; then
    CANN_PATH="${ASCEND_HOME_PATH}"
elif [ -n "${ASCEND_HOME}" ]; then
    CANN_PATH="${ASCEND_HOME}"
else
    CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] 未找到CANN安装目录: ${CANN_PATH}"
    echo "[ERROR] 请先设置 ASCEND_HOME_PATH 或 ASCEND_HOME 环境变量，例如："
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

CMAKE_ARGS="-DASCEND_COMPUTE_UNIT=${COMPUTE_UNIT}"
CMAKE_ARGS="${CMAKE_ARGS} -DASCEND_CANN_PACKAGE_PATH=${CANN_PATH}"

if [ ! -d "${BUILD_PATH}" ]; then
    mkdir -p "${BUILD_PATH}"
fi
[ -f "${BUILD_PATH}/CMakeCache.txt" ] && rm -f "${BUILD_PATH}/CMakeCache.txt"

echo "----------------------------------------------------------------"
echo "[INFO] Configuring project..."
echo "[INFO] CANN_PATH: ${CANN_PATH}"
echo "[INFO] COMPUTE_UNIT: ${COMPUTE_UNIT}"
echo "[INFO] CMAKE_ARGS: ${CMAKE_ARGS}"
cd "${BUILD_PATH}"
cmake ${CMAKE_ARGS} "${BASE_PATH}"

echo "----------------------------------------------------------------"
echo "[INFO] Building project with ${THREAD_NUM} threads..."
cmake --build . --target all binary package install -- -j ${THREAD_NUM}

# 检查构建产物
KERNEL_O=$(find "${BUILD_PATH}/op_kernel/ascendc_kernels/binary/${COMPUTE_UNIT}" -name "*.o" 2>/dev/null | head -1)
if [ -z "${KERNEL_O}" ]; then
    echo "[ERROR] Kernel binary not found"
    exit 1
fi

PKG_PATH=$(ls "${BUILD_PATH}"/custom_opp_*.run 2>/dev/null | head -n 1)
if [ -z "${PKG_PATH}" ] || [ ! -f "${PKG_PATH}" ] || [ ! -s "${PKG_PATH}" ]; then
    echo "[ERROR] Operator package (custom_opp_*.run) not found"
    exit 1
fi

echo "----------------------------------------------------------------"
echo "[INFO] Build completed successfully!"
echo "[INFO] Kernel binary: ${KERNEL_O}"
echo "[INFO] Operator package: ${PKG_PATH}"
echo "[INFO] 部署算子: bash ${PKG_PATH} --install-path=<安装目录>"
echo "[INFO] 设置环境: export ASCEND_CUSTOM_OPP_PATH=<算子包安装目录>"
