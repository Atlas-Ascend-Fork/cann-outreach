#!/bin/bash
# ============================================================================
# Relu 算子构建入口
# ============================================================================
#
# 功能：检查 CANN 环境，调用 CMake 完成 Relu 算子 Kernel 库与 Host 直调程序的构建。
# 用法：bash build.sh [选项]
#
# 选项：
#   --run-mode <cpu|sim|npu>   运行模式，默认 npu
#                              cpu: CPU 调试（tikicpulib，无需 NPU）
#                              sim: 仿真运行（需安装仿真器）
#                              npu: 真机运行
#   --soc-version <SOC>        SoC 型号，默认 Ascend910B1
#   --build-type <TYPE>        Release / Debug，默认 Release
#   --jobs <N>                 并行编译任务数，默认取 nproc
#   --ascend-home <PATH>       CANN 安装路径，默认依次取 ASCEND_HOME_PATH、
#                              ~/Ascend/ascend-toolkit/latest、/usr/local/Ascend/ascend-toolkit/latest
#   --clean                    构建前清空 build/ 目录
#   -h, --help                 打印帮助
#
# 示例：
#   bash build.sh                                     # 默认真机模式构建
#   bash build.sh --run-mode cpu                      # CPU 调试模式构建
#   bash build.sh --run-mode npu --soc-version Ascend910B4 --jobs 8
#
# 产物：build/relu_custom（Host 直调可执行程序）及 build/libascendc_kernels_*.so
# ============================================================================

set -e
set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"

RUN_MODE="npu"
SOC_VERSION="Ascend910B1"
BUILD_TYPE="Release"
JOBS=""
CLEAN=0
ASCEND_INSTALL_PATH=""

usage() {
    cat <<'EOF'
Relu 算子构建入口

用法: bash build.sh [选项]

选项:
  --run-mode <cpu|sim|npu>   运行模式，默认 npu
                              cpu: CPU 调试（tikicpulib，无需 NPU）
                              sim: 仿真运行（需安装仿真器）
                              npu: 真机运行
  --soc-version <SOC>        SoC 型号，默认 Ascend910B1
  --build-type <TYPE>        Release / Debug，默认 Release
  --jobs <N>                 并行编译任务数，默认取 nproc
  --ascend-home <PATH>       CANN 安装路径，默认依次取 ASCEND_HOME_PATH、
                             ~/Ascend/ascend-toolkit/latest、/usr/local/Ascend/ascend-toolkit/latest
  --clean                    构建前清空 build/ 目录
  -h, --help                 打印帮助

示例:
  bash build.sh                                     # 默认真机模式构建
  bash build.sh --run-mode cpu                      # CPU 调试模式构建
  bash build.sh --run-mode npu --soc-version Ascend910B4 --jobs 8

产物: build/relu_custom（Host 直调可执行程序）及 build/libascendc_kernels_*.so
EOF
}

# ---------------------------------------------------------------------------
# 解析命令行参数
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-mode)
            [[ $# -ge 2 ]] || { echo "[ERROR] --run-mode 缺少参数值" >&2; exit 1; }
            RUN_MODE="$2"; shift 2 ;;
        --run-mode=*)
            RUN_MODE="${1#*=}"; shift ;;
        --soc-version)
            [[ $# -ge 2 ]] || { echo "[ERROR] --soc-version 缺少参数值" >&2; exit 1; }
            SOC_VERSION="$2"; shift 2 ;;
        --soc-version=*)
            SOC_VERSION="${1#*=}"; shift ;;
        --build-type)
            [[ $# -ge 2 ]] || { echo "[ERROR] --build-type 缺少参数值" >&2; exit 1; }
            BUILD_TYPE="$2"; shift 2 ;;
        --build-type=*)
            BUILD_TYPE="${1#*=}"; shift ;;
        --jobs)
            [[ $# -ge 2 ]] || { echo "[ERROR] --jobs 缺少参数值" >&2; exit 1; }
            JOBS="$2"; shift 2 ;;
        --jobs=*)
            JOBS="${1#*=}"; shift ;;
        --ascend-home)
            [[ $# -ge 2 ]] || { echo "[ERROR] --ascend-home 缺少参数值" >&2; exit 1; }
            ASCEND_INSTALL_PATH="$2"; shift 2 ;;
        --ascend-home=*)
            ASCEND_INSTALL_PATH="${1#*=}"; shift ;;
        --clean)
            CLEAN=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "[ERROR] 未知参数: $1" >&2
            usage
            exit 1 ;;
    esac
done

case "${RUN_MODE}" in
    cpu|sim|npu) ;;
    *)
        echo "[ERROR] 非法的 --run-mode: ${RUN_MODE}，可选值为 cpu / sim / npu" >&2
        exit 1 ;;
esac

case "${BUILD_TYPE}" in
    Release|Debug|RelWithDebInfo|MinSizeRel) ;;
    *)
        echo "[ERROR] 非法的 --build-type: ${BUILD_TYPE}，可选 Release / Debug" >&2
        exit 1 ;;
esac

if [[ -n "${JOBS}" && ! "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --jobs 必须为正整数: ${JOBS}" >&2
    exit 1
fi

# 常见 910B / 310B SoC 白名单：不在列表内仅告警，交由 CANN 编译链最终校验
SOC_VERSION_LIST="Ascend910A Ascend910B Ascend910B1 Ascend910B2 Ascend910B3 Ascend910B4 \
Ascend310B1 Ascend310B2 Ascend310B3 Ascend310B4 Ascend310P1 Ascend310P3"
if [[ " ${SOC_VERSION_LIST} " != *" ${SOC_VERSION} "* ]]; then
    echo "[WARN] ${SOC_VERSION} 不在已知 SoC 列表内，请确认 CANN 是否支持该型号" >&2
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] 未找到 cmake，请先安装 cmake (>= 3.16) 或加载 CANN 环境" >&2
    exit 1
fi
if [[ -z "${JOBS}" ]]; then
    JOBS=$(nproc 2>/dev/null || echo 8)
fi

# ---------------------------------------------------------------------------
# 解析 CANN 安装路径并加载环境变量
# ---------------------------------------------------------------------------
if [[ -n "${ASCEND_INSTALL_PATH}" ]]; then
    _ASCEND_HOME="${ASCEND_INSTALL_PATH}"
elif [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
    _ASCEND_HOME="${ASCEND_HOME_PATH}"
elif [[ -d "${HOME}/Ascend/ascend-toolkit/latest" ]]; then
    _ASCEND_HOME="${HOME}/Ascend/ascend-toolkit/latest"
else
    _ASCEND_HOME="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [[ ! -d "${_ASCEND_HOME}" ]]; then
    echo "[ERROR] 未找到 CANN 安装目录: ${_ASCEND_HOME}" >&2
    echo "        请先安装 CANN 并 source set_env.sh，或使用 --ascend-home 指定路径" >&2
    exit 1
fi

export ASCEND_HOME_PATH="${_ASCEND_HOME}"
export ASCEND_TOOLKIT_HOME="${_ASCEND_HOME}"
echo "[INFO] CANN 路径: ${ASCEND_HOME_PATH}"
echo "[INFO] 运行模式: ${RUN_MODE}, SoC: ${SOC_VERSION}, 构建类型: ${BUILD_TYPE}"

if [[ -f "${_ASCEND_HOME}/bin/setenv.bash" ]]; then
    # shellcheck disable=SC1090,SC1091
    source "${_ASCEND_HOME}/bin/setenv.bash" || echo "[WARN] setenv.bash 返回非 0，继续构建" >&2
elif [[ -f "${_ASCEND_HOME}/set_env.sh" ]]; then
    # shellcheck disable=SC1090,SC1091
    source "${_ASCEND_HOME}/set_env.sh" || echo "[WARN] set_env.sh 返回非 0，继续构建" >&2
else
    echo "[WARN] 未找到 CANN 环境脚本（bin/setenv.bash 或 set_env.sh），请确认已正确安装 CANN" >&2
fi

# ---------------------------------------------------------------------------
# 清理并构建
# ---------------------------------------------------------------------------
if [[ "${CLEAN}" -eq 1 ]]; then
    if [[ -n "${BUILD_DIR}" && "${BUILD_DIR}" != "/" ]]; then
        rm -rf "${BUILD_DIR}"
    fi
fi
mkdir -p "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DRUN_MODE="${RUN_MODE}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"

cmake --build "${BUILD_DIR}" -j "${JOBS}"

BIN="${BUILD_DIR}/relu_custom"
if [[ -x "${BIN}" ]]; then
    echo "[INFO] 构建成功: ${BIN}"
    echo "[INFO] 运行示例: ${BIN} --shape 2,2,4,128" \
         "--input ${BUILD_DIR}/input/input_x.bin --output ${BUILD_DIR}/output/output_y.bin"
else
    echo "[ERROR] 构建结束但未找到可执行文件: ${BIN}" >&2
    exit 1
fi
