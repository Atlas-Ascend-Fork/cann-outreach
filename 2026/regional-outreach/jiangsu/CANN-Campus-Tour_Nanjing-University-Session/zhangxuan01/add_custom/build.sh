#!/bin/bash
# =============================================================================
# build.sh - add_custom 算子工程构建入口
#
# 用法：
#   ./build.sh                                   # 默认目标 ascend910b，产物在 ./build
#   ./build.sh -t ascend310p                     # 指定目标 AI 处理器系列
#   ./build.sh -c /usr/local/Ascend/ascend-toolkit/latest
#   ./build.sh -j 8 -b ./build_out               # 指定并行度与构建目录
#   ./build.sh -h                                # 查看帮助
#
# 参数：
#   -t <soc>   目标 AI 处理器系列，默认 ascend910b
#   -c <path>  CANN Toolkit 安装路径，默认取 ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME
#   -j <n>     并行编译任务数，默认取 CPU 核数
#   -b <dir>   构建目录，默认 <工程根目录>/build
#   -h         打印本帮助
#
# 前置条件：已安装 CANN Toolkit（含 compiler/tikcpp/ascendc_kernel_cmake）、CMake >= 3.16。
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

print_help() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

# --------------------------------- 默认参数 ---------------------------------
SOC_SERIES="ascend910b"
BUILD_DIR="${SCRIPT_DIR}/build"
JOBS="$(nproc 2>/dev/null || echo 4)"
CANN_PATH=""

# --------------------------------- 参数解析 ---------------------------------
while getopts "t:c:j:b:h" opt; do
    case "${opt}" in
        t) SOC_SERIES="${OPTARG}" ;;
        c) CANN_PATH="${OPTARG}" ;;
        j) JOBS="${OPTARG}" ;;
        b) BUILD_DIR="${OPTARG}" ;;
        h) print_help; exit 0 ;;
        *)
            echo "未知参数: -${OPTARG}" >&2
            echo "使用 ./build.sh -h 查看帮助" >&2
            exit 1
            ;;
    esac
done

# ------------------------- 定位 CANN 并加载环境变量 -------------------------
if [ -z "${CANN_PATH}" ]; then
    if [ -n "${ASCEND_HOME_PATH:-}" ]; then
        CANN_PATH="${ASCEND_HOME_PATH}"
    elif [ -n "${ASCEND_TOOLKIT_HOME:-}" ]; then
        CANN_PATH="${ASCEND_TOOLKIT_HOME}"
    else
        CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    fi
fi

if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] CANN 安装路径不存在: ${CANN_PATH}" >&2
    echo "        请用 -c <path> 指定正确路径，或先执行: source <CANN>/set_env.sh" >&2
    exit 1
fi

if [ ! -d "${CANN_PATH}/compiler/tikcpp/ascendc_kernel_cmake" ]; then
    echo "[ERROR] ${CANN_PATH} 下缺少 compiler/tikcpp/ascendc_kernel_cmake" >&2
    echo "        请确认该路径为 CANN Toolkit（含算子工程编译框架）的安装目录" >&2
    exit 1
fi

if [ -f "${CANN_PATH}/set_env.sh" ]; then
    echo "==> 加载 CANN 环境变量: ${CANN_PATH}/set_env.sh"
    # shellcheck disable=SC1090
    source "${CANN_PATH}/set_env.sh"
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] 未找到 cmake，请先安装 CMake >= 3.16" >&2
    exit 1
fi

# --------------------------------- 开始构建 ---------------------------------
mkdir -p "${BUILD_DIR}"

echo "==> CANN 路径 : ${CANN_PATH}"
echo "==> 目标芯片  : ${SOC_SERIES}"
echo "==> 构建目录  : ${BUILD_DIR}"
echo "==> 并行任务  : ${JOBS}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
    -DASCEND_COMPUTE_UNIT="${SOC_SERIES}" \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "${BUILD_DIR}" --parallel "${JOBS}"

echo ""
echo "==> 构建完成，产物目录: ${BUILD_DIR}"
echo "    若生成 custom_opp_*.run，可执行 ./custom_opp_*.run --quiet 安装算子包"
