#!/usr/bin/env bash
# =============================================================================
# gcd123 一键验证入口
#
# 流程：加载 CANN 环境 -> 构建算子 -> 运行功能验证脚本
#
# 用法:
#   bash scripts/verify_gcd123.sh                 # 构建 + NPU 功能验证
#   bash scripts/verify_gcd123.sh --ref-only      # 构建 + 仅参考实现自检
#   bash scripts/verify_gcd123.sh --skip-build    # 跳过构建，直接验证
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SKIP_BUILD=0
EXTRA_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
        *) EXTRA_ARGS+=("${arg}") ;;
    esac
done

# ------------------------- 1. 加载 CANN 环境 -------------------------
load_cann_env() {
    if [ -n "${CANN_PATH:-}" ] && [ -f "${CANN_PATH}/ascend-toolkit/set_env.sh" ]; then
        # shellcheck disable=SC1091
        source "${CANN_PATH}/ascend-toolkit/set_env.sh"
        return 0
    fi
    if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
        # shellcheck disable=SC1091
        source "${ASCEND_HOME_PATH}/set_env.sh"
        return 0
    fi
    if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
        # shellcheck disable=SC1091
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        return 0
    fi
    return 1
}

if ! load_cann_env; then
    echo "[WARN] 未找到 CANN 环境。" >&2
    echo "       若仅做参考实现自检，可继续（--ref-only）；" >&2
    echo "       若需构建 / NPU 验证，请先 source <CANN>/ascend-toolkit/set_env.sh。" >&2
fi

# ------------------------- 2. 构建算子 -------------------------
if [ "${SKIP_BUILD}" -eq 1 ]; then
    echo "[INFO] --skip-build：跳过构建。"
else
    echo "[INFO] 开始构建算子 ..."
    bash "${ROOT_DIR}/build.sh"
fi

# ------------------------- 3. 运行功能验证 -------------------------
echo "[INFO] 运行功能验证脚本 ..."
python3 "${SCRIPT_DIR}/test_gcd123.py" "${EXTRA_ARGS[@]}"
rc=$?

if [ "${rc}" -eq 0 ]; then
    echo "[INFO] 验证通过。"
else
    echo "[ERROR] 验证失败 (exit=${rc})。" >&2
fi
exit "${rc}"
