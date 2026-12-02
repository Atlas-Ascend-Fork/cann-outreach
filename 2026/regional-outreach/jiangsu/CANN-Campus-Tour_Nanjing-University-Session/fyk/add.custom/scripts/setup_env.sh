#!/usr/bin/env bash
# ==============================================================================
# CANN 环境加载脚本 (辅助)
#
# 用法 (二选一):
#   1. 直接运行，加载到当前 shell 的子环境:
#        bash scripts/setup_env.sh
#   2. source 加载，使当前 shell 生效 (推荐，便于后续运行测试):
#        source scripts/setup_env.sh
#
# 作用: 自动定位并 source CANN 的 set_env.sh，注入 ASCEND_HOME_PATH 等变量。
# ==============================================================================

# 常见的 CANN 安装位置
_CANDIDATES=(
    "${HOME}/Ascend/ascend-toolkit/set_env.sh"
    "${HOME}/Ascend/ascend-toolkit/set_env.sh"
    "/usr/local/Ascend/ascend-toolkit/set_env.sh"
    "/usr/local/Ascend/cann/set_env.sh"
    "/usr/local/Ascend/ascend-toolkit/set_env.sh"
)

_ENV_LOADED=0
for _path in "${_CANDIDATES[@]}"; do
    if [ -f "${_path}" ]; then
        # shellcheck disable=SC1090
        source "${_path}"
        _ENV_LOADED=1
        break
    fi
done

if [ "${_ENV_LOADED}" -eq 1 ]; then
    echo "[setup_env] CANN 环境已加载"
    echo "[setup_env] ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
    return 0 2>/dev/null || exit 0
else
    echo "[setup_env] [ERROR] 未找到 set_env.sh。"
    echo "[setup_env] 请确认已安装 CANN 工具包，或手动执行:"
    echo "    source <cann_install_dir>/set_env.sh"
    return 1 2>/dev/null || exit 1
fi
