#!/bin/bash
# ============================================================================
# Relu 算子一键测试脚本
# ============================================================================
#
# 流程：构建（可选跳过）-> 生成输入/golden 数据 -> 运行算子 -> 校验结果。
#      测试数据统一存放在 build/input、build/output 下，不污染工程根目录，
#      交付前删除 build/ 即可清除全部构建与测试残留。
# 用法：bash scripts/run_test.sh [选项]
#
# 选项：
#   --run-mode <cpu|sim|npu>  运行模式，默认 npu（同 build.sh）
#   --soc-version <SOC>       SoC 型号，默认 Ascend910B1
#   --shape <N4,N3,N2,N1>     测试 shape，默认 2,2,4,128
#   --ascend-home <PATH>      CANN 安装路径（默认自动探测）
#   --skip-build              跳过构建，直接使用已有的 build/relu_custom
#   -h, --help                打印帮助
#
# 示例：
#   bash scripts/run_test.sh --run-mode cpu --shape 2,2,4,128
#   bash scripts/run_test.sh --shape 8,16,32,32 --skip-build
# ============================================================================

set -e
set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -z "${SCRIPT_DIR}" || "${SCRIPT_DIR}" == "/" ]]; then
    echo "[ERROR] 无法解析工程根目录，拒绝继续" >&2
    exit 1
fi

BUILD_DIR="${SCRIPT_DIR}/build"
BIN="${BUILD_DIR}/relu_custom"
INPUT_DIR="${BUILD_DIR}/input"
OUTPUT_DIR="${BUILD_DIR}/output"

RUN_MODE="npu"
SOC_VERSION="Ascend910B1"
SHAPE="2,2,4,128"
SKIP_BUILD=0
ASCEND_INSTALL_PATH=""

usage() {
    cat <<'EOF'
Relu 算子一键测试脚本：构建（可选跳过）-> 生成数据 -> 运行算子 -> 校验结果

用法: bash scripts/run_test.sh [选项]

选项:
  --run-mode <cpu|sim|npu>  运行模式，默认 npu（同 build.sh）
  --soc-version <SOC>       SoC 型号，默认 Ascend910B1
  --shape <N4,N3,N2,N1>     测试 shape，默认 2,2,4,128
  --ascend-home <PATH>      CANN 安装路径（默认自动探测）
  --skip-build              跳过构建，直接使用已有的 build/relu_custom
  -h, --help                打印帮助

示例:
  bash scripts/run_test.sh --run-mode cpu --shape 2,2,4,128
  bash scripts/run_test.sh --shape 8,16,32,32 --skip-build
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-mode|--mode)
            [[ $# -ge 2 ]] || { echo "[ERROR] $1 缺少参数值" >&2; exit 1; }
            RUN_MODE="$2"; shift 2 ;;
        --run-mode=*|--mode=*)
            RUN_MODE="${1#*=}"; shift ;;
        --soc-version)
            [[ $# -ge 2 ]] || { echo "[ERROR] --soc-version 缺少参数值" >&2; exit 1; }
            SOC_VERSION="$2"; shift 2 ;;
        --soc-version=*)
            SOC_VERSION="${1#*=}"; shift ;;
        --shape)
            [[ $# -ge 2 ]] || { echo "[ERROR] --shape 缺少参数值" >&2; exit 1; }
            SHAPE="$2"; shift 2 ;;
        --shape=*)
            SHAPE="${1#*=}"; shift ;;
        --ascend-home)
            [[ $# -ge 2 ]] || { echo "[ERROR] --ascend-home 缺少参数值" >&2; exit 1; }
            ASCEND_INSTALL_PATH="$2"; shift 2 ;;
        --ascend-home=*)
            ASCEND_INSTALL_PATH="${1#*=}"; shift ;;
        --skip-build)
            SKIP_BUILD=1; shift ;;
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

# ---------------------------------------------------------------------------
# 解析 CANN 路径并加载运行期环境（真机 / 仿真 / CPU 调试）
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
export ASCEND_HOME_PATH="${_ASCEND_HOME}"
export ASCEND_TOOLKIT_HOME="${_ASCEND_HOME}"
if [[ ! -d "${_ASCEND_HOME}" ]]; then
    echo "[WARN] 未找到 CANN 安装目录: ${_ASCEND_HOME}" >&2
fi
if [[ -f "${_ASCEND_HOME}/bin/setenv.bash" ]]; then
    # shellcheck disable=SC1090,SC1091
    source "${_ASCEND_HOME}/bin/setenv.bash" || echo "[WARN] setenv.bash 返回非 0，继续执行" >&2
elif [[ -f "${_ASCEND_HOME}/set_env.sh" ]]; then
    # shellcheck disable=SC1090,SC1091
    source "${_ASCEND_HOME}/set_env.sh" || echo "[WARN] set_env.sh 返回非 0，继续执行" >&2
else
    echo "[WARN] 未找到 CANN 环境脚本（bin/setenv.bash 或 set_env.sh）" >&2
fi

# ---------------------------------------------------------------------------
# 0. 检查依赖
# ---------------------------------------------------------------------------
PYTHON="${PYTHON:-python3}"
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
    echo "[ERROR] 未找到 ${PYTHON}，请安装 Python 3 或通过 PYTHON 环境变量指定解释器" >&2
    exit 1
fi
if ! "${PYTHON}" -c 'import numpy' >/dev/null 2>&1; then
    echo "[ERROR] 缺少 numpy，请执行 pip install 'numpy>=1.17'（生成数据需要 numpy.random.default_rng）" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 1. 构建
# ---------------------------------------------------------------------------
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    echo "[run_test] 步骤 1/4: 构建算子（--run-mode ${RUN_MODE}, --soc-version ${SOC_VERSION}）"
    bash "${SCRIPT_DIR}/build.sh" --run-mode "${RUN_MODE}" --soc-version "${SOC_VERSION}"
else
    echo "[run_test] 步骤 1/4: 跳过构建"
    if [[ ! -x "${BIN}" ]]; then
        echo "[ERROR] 未找到可执行文件 ${BIN}，请先执行 bash build.sh --run-mode ${RUN_MODE}" >&2
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# 2. 生成测试数据（统一放在 build/ 下）
# ---------------------------------------------------------------------------
echo "[run_test] 步骤 2/4: 生成测试数据（shape = ${SHAPE}）"
rm -rf "${INPUT_DIR}" "${OUTPUT_DIR}"
mkdir -p "${INPUT_DIR}" "${OUTPUT_DIR}"
"${PYTHON}" "${SCRIPT_DIR}/scripts/gen_data.py" \
    --shape "${SHAPE}" \
    --input-dir "${INPUT_DIR}" \
    --output-dir "${OUTPUT_DIR}"

# ---------------------------------------------------------------------------
# 3. 运行算子
# ---------------------------------------------------------------------------
echo "[run_test] 步骤 3/4: 运行算子（run mode = ${RUN_MODE}）"
export LD_LIBRARY_PATH="${BUILD_DIR}:${_ASCEND_HOME}/lib64:${LD_LIBRARY_PATH:-}"
case "${RUN_MODE}" in
    cpu)
        export LD_LIBRARY_PATH="${_ASCEND_HOME}/tools/tikicpulib/lib:${_ASCEND_HOME}/tools/tikicpulib/lib/${SOC_VERSION}:${_ASCEND_HOME}/tools/simulator/${SOC_VERSION}/lib:${LD_LIBRARY_PATH}" ;;
    sim)
        export LD_LIBRARY_PATH="${_ASCEND_HOME}/tools/simulator/${SOC_VERSION}/lib:${LD_LIBRARY_PATH}" ;;
esac

"${BIN}" --shape "${SHAPE}" \
    --input "${INPUT_DIR}/input_x.bin" \
    --output "${OUTPUT_DIR}/output_y.bin"

# ---------------------------------------------------------------------------
# 4. 校验结果
# ---------------------------------------------------------------------------
echo "[run_test] 步骤 4/4: 校验结果"
"${PYTHON}" "${SCRIPT_DIR}/scripts/verify_result.py" \
    "${OUTPUT_DIR}/output_y.bin" \
    "${OUTPUT_DIR}/golden.bin"

echo "[run_test] 测试完成: PASS"
