#!/usr/bin/env bash
#
# add_custom 算子一键构建脚本
# 流程：CANN 环境检查 -> 编译算子包 -> 部署 -> 编译验证工程 -> 运行验证
#
# 用法：
#   ./build.sh                          # 使用默认 SOC 系列（占位符 ascendxxx，需自行确认）
#   ./build.sh -s Ascend910B            # 指定 SOC 系列，完成 编译 + 部署 + 验证
#   ./build.sh -s Ascend910B -k         # 只编译并部署算子，跳过验证工程
#
set -euo pipefail

# ---------- 默认参数 ----------
CANN_HOME="${CANN_HOME:-/usr/local/Ascend/cann}"
SOC_SERIES="${ASCEND_SOC_SERIES:-ascendxxx}"
SKIP_TEST=0
JOBS=8

usage() {
    cat <<'EOF'
用法: ./build.sh [选项]
  -s, --soc <series>    指定 AI 处理器系列（SOC），如 Ascend910B / Ascend310P3 / AtlasA2
  -c, --cann <path>     CANN 安装路径（默认 /usr/local/Ascend/cann）
  -j, --jobs <n>        并行编译任务数（默认 8）
  -k, --skip-test       只编译并部署算子，跳过验证工程
  -h, --help            显示本帮助
EOF
}

# ---------- 参数解析 ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--soc)       SOC_SERIES="$2"; shift 2 ;;
        -c|--cann)      CANN_HOME="$2"; shift 2 ;;
        -j|--jobs)      JOBS="$2"; shift 2 ;;
        -k|--skip-test) SKIP_TEST=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *) echo "未知参数: $1" >&2; usage; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OP_DIR="${SCRIPT_DIR}/AddCustom"
TEST_DIR="${SCRIPT_DIR}/AddCustomTest"

log()  { echo -e "\033[32m[build]\033[0m $*"; }
warn() { echo -e "\033[33m[warn ]\033[0m $*"; }
err()  { echo -e "\033[31m[error]\033[0m $*" >&2; }

# ---------- 1. 环境检查 ----------
[[ -f "${CANN_HOME}/set_env.sh" ]] || { err "未找到 ${CANN_HOME}/set_env.sh，请确认 CANN 已安装或用 -c 指定正确路径"; exit 1; }
[[ "${SOC_SERIES}" == "ascendxxx" ]] && warn "SOC 系列仍为占位符 ascendxxx，请确认是否需替换（用 -s 指定实际系列）"
log "加载 CANN 环境变量: ${CANN_HOME}/set_env.sh"
# shellcheck disable=SC1090
source "${CANN_HOME}/set_env.sh"

# ---------- 2. 编译算子包 ----------
log "配置算子工程 (SOC=${SOC_SERIES})"
cmake -S "${OP_DIR}" -B "${OP_DIR}/build" -DASCEND_SOC_SERIES="${SOC_SERIES}"
log "编译算子包"
cmake --build "${OP_DIR}/build" --target binary package --parallel "${JOBS}"

# ---------- 3. 部署 ----------
RUN_PKG="$(ls "${OP_DIR}"/build/custom_opp_*.run 2>/dev/null | head -n1 || true)"
if [[ -z "${RUN_PKG}" ]]; then
    err "未找到算子安装包 custom_opp_*.run，部署终止"
    exit 1
fi
log "部署算子包: ${RUN_PKG}"
if [[ -x "${RUN_PKG}" ]]; then "${RUN_PKG}"; else bash "${RUN_PKG}"; fi

# 设置单算子 API 库路径（供验证工程链接 / 运行）
OP_API_LIB="${ASCEND_OPP_PATH}/vendors/customize/op_api/lib"
export LD_LIBRARY_PATH="${OP_API_LIB}:${LD_LIBRARY_PATH:-}"
log "已设置 LD_LIBRARY_PATH: ${OP_API_LIB}"

# ---------- 4. 验证 ----------
if [[ "${SKIP_TEST}" == "1" ]]; then
    log "已跳过验证工程（--skip-test）"
else
    log "编译验证工程"
    cmake -S "${TEST_DIR}" -B "${TEST_DIR}/build" -DCMAKE_SKIP_RPATH=TRUE
    cmake --build "${TEST_DIR}/build" --parallel "${JOBS}"
    log "运行验证"
    RESULT_FILE="$(mktemp)"
    set +e
    (cd "${TEST_DIR}/output" && ./execute_add_op) 2>&1 | tee "${RESULT_FILE}"
    TEST_EXIT=${PIPESTATUS[0]}
    set -e
    if [[ "${TEST_EXIT}" -eq 0 ]] && grep -q "test pass" "${RESULT_FILE}"; then
        log "验证通过：test pass"
    else
        err "验证失败（exit=${TEST_EXIT}），请查看上方输出"
        rm -f "${RESULT_FILE}"
        exit 1
    fi
    rm -f "${RESULT_FILE}"
fi

log "全部完成 ✅"
