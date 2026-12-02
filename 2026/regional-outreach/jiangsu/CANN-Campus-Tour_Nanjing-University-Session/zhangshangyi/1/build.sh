#!/usr/bin/env bash
# ==============================================================================
# add_custom 算子工程构建入口
#
# 用途：配置 CANN 环境 -> CMake 配置 -> 编译 Kernel/Host -> 安装产物到 out/
#
# 用法：bash build.sh [options]
#   -r, --run-mode <cpu|sim|npu>       运行模式，默认 npu
#   -v, --soc-version <SOC_VERSION>    芯片型号，默认 Ascend910B1
#   -i, --install-path <CANN_PATH>     CANN 开发套件安装路径
#   -b, --build-type <Release|Debug>   构建类型，默认 Release
#   -p, --install-prefix <DIR>         产物安装目录，默认 ./out
#   -j, --jobs <N>                     并行编译线程数
#   -h, --help                         显示帮助
#
# 说明：本脚本只是构建入口，不会生成任何 Git 元数据、缓存或日志到交付目录。
# ==============================================================================
set -e

CURRENT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${CURRENT_DIR}"

RUN_MODE="npu"
SOC_VERSION="Ascend910B1"
BUILD_TYPE="Release"
INSTALL_PREFIX="${CURRENT_DIR}/out"
CANN_PATH=""
JOBS=$(nproc 2>/dev/null || echo 4)

usage() {
    cat <<'EOF'
Usage: bash build.sh [options]
  -r, --run-mode <cpu|sim|npu>      运行模式（默认 npu）
  -v, --soc-version <SOC_VERSION>   芯片型号（默认 Ascend910B1）
  -i, --install-path <CANN_PATH>    CANN 开发套件安装路径
  -b, --build-type <Release|Debug>  构建类型（默认 Release）
  -p, --install-prefix <DIR>        产物安装目录（默认 ./out）
  -j, --jobs <N>                    并行编译线程数
  -h, --help                        显示本帮助
EOF
}

require_value() {
    if [[ $# -lt 2 || -z "${2:-}" || "${2:-}" == -* ]]; then
        echo "[ERROR] missing value for option: $1"
        usage
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -r|--run-mode)       require_value "$@"; RUN_MODE="$2";       shift 2 ;;
        -v|--soc-version)    require_value "$@"; SOC_VERSION="$2";    shift 2 ;;
        -i|--install-path)   require_value "$@"; CANN_PATH="$2";      shift 2 ;;
        -b|--build-type)     require_value "$@"; BUILD_TYPE="$2";     shift 2 ;;
        -p|--install-prefix) require_value "$@"; INSTALL_PREFIX="$2"; shift 2 ;;
        -j|--jobs)           require_value "$@"; JOBS="$2";           shift 2 ;;
        -h|--help)           usage; exit 0 ;;
        *) echo "[ERROR] unknown option: $1"; usage; exit 1 ;;
    esac
done

if [[ "$RUN_MODE" != "cpu" && "$RUN_MODE" != "sim" && "$RUN_MODE" != "npu" ]]; then
    echo "[ERROR] invalid RUN_MODE: ${RUN_MODE}, expect cpu / sim / npu"
    exit 1
fi

VERSION_LIST="Ascend910A Ascend910B Ascend910B1 Ascend910B2 Ascend910B3 Ascend910B4 \
Ascend310P1 Ascend310P3 Ascend310B1 Ascend310B2 Ascend310B3 Ascend310B4"
if [[ " ${VERSION_LIST} " != *" ${SOC_VERSION} "* ]]; then
    echo "[WARN] SOC_VERSION=${SOC_VERSION} 不在常用型号列表中，请确认芯片型号是否正确"
fi

# ------------------------------------------------------------- 定位 CANN 路径
if [[ -z "${CANN_PATH}" ]]; then
    if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
        CANN_PATH="${ASCEND_HOME_PATH}"
    elif [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]]; then
        CANN_PATH="${ASCEND_TOOLKIT_HOME}"
    elif [[ -d "${HOME}/Ascend/ascend-toolkit/latest" ]]; then
        CANN_PATH="${HOME}/Ascend/ascend-toolkit/latest"
    else
        CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    fi
fi
export ASCEND_HOME_PATH="${CANN_PATH}"
export ASCEND_TOOLKIT_HOME="${CANN_PATH}"

if [[ ! -d "${CANN_PATH}" ]]; then
    echo "[ERROR] CANN path does not exist: ${CANN_PATH}"
    echo "[ERROR] please pass -i <CANN_PATH> or set ASCEND_HOME_PATH"
    exit 1
fi

# ------------------------------------------------------------- 加载 CANN 环境
if [[ -f "${CANN_PATH}/bin/setenv.bash" ]]; then
    # shellcheck disable=SC1091
    source "${CANN_PATH}/bin/setenv.bash"
elif [[ -f "${CANN_PATH}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CANN_PATH}/set_env.sh"
elif [[ -f "$(dirname "${CANN_PATH}")/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$(dirname "${CANN_PATH}")/set_env.sh"
else
    echo "[WARN] setenv.bash / set_env.sh not found, make sure CANN env is sourced"
fi

if [[ "$RUN_MODE" == "sim" ]]; then
    export LD_LIBRARY_PATH="${CANN_PATH}/tools/simulator/${SOC_VERSION}/lib:${LD_LIBRARY_PATH:-}"
elif [[ "$RUN_MODE" == "cpu" ]]; then
    export LD_LIBRARY_PATH="${CANN_PATH}/tools/tikicpulib/lib:${CANN_PATH}/tools/tikicpulib/lib/${SOC_VERSION}:${LD_LIBRARY_PATH:-}"
fi

echo "[INFO] RUN_MODE      = ${RUN_MODE}"
echo "[INFO] SOC_VERSION   = ${SOC_VERSION}"
echo "[INFO] CANN_PATH     = ${CANN_PATH}"
echo "[INFO] BUILD_TYPE    = ${BUILD_TYPE}"
echo "[INFO] INSTALL_PREFIX= ${INSTALL_PREFIX}"

# ------------------------------------------------------------- 配置 / 编译 / 安装
rm -rf build out
cmake -B build \
    -DRUN_MODE="${RUN_MODE}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}"
cmake --build build -j "${JOBS}"
cmake --install build

echo "[INFO] build success."
echo "[INFO] host executable: ${INSTALL_PREFIX}/bin/add_custom_test"
echo "[INFO] next step: bash scripts/run_test.sh"
