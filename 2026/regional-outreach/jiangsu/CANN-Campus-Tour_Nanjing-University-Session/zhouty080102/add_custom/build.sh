#!/usr/bin/env bash
# add_custom 算子构建入口。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 按环境实际情况加载 CANN 环境变量；未找到时使用当前终端已配置的环境。
if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/cann/set_env.sh
elif [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
elif [[ -n "${ASCEND_HOME_PATH:-}" && -f "$ASCEND_HOME_PATH/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$ASCEND_HOME_PATH/set_env.sh"
fi

CMAKE_EXTRA_ARGS=()
if [[ -n "${ASCEND_SOC_SERIES:-}" ]]; then
    CMAKE_EXTRA_ARGS+=("-DASCEND_SOC_SERIES=${ASCEND_SOC_SERIES}")
fi
if [[ -n "${VENDOR_NAME:-}" ]]; then
    CMAKE_EXTRA_ARGS+=("-Dvendor_name=${VENDOR_NAME}")
fi

cmake -S . -B build "${CMAKE_EXTRA_ARGS[@]}"
cmake --build build --target binary package --parallel 8

echo "Build finished."
echo "Operator package:"
ls -1 build/custom_opp_*.run 2>/dev/null || true
