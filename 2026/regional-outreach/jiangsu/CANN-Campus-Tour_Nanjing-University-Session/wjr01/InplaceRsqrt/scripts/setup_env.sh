#!/usr/bin/env bash
# =============================================================================
# 加载 CANN 构建 / 运行环境。
# 由 build.sh 或用户在 shell 中 source：
#   source scripts/setup_env.sh
# =============================================================================

# CANN toolkit 根目录（可预先 export 覆盖）
: "${ASCEND_TOOLKIT_HOME:=/usr/local/Ascend/ascend-toolkit/latest}"
export ASCEND_TOOLKIT_HOME

# 若 toolkit 自带 set_env.sh，加载之（设置 PATH / LD_LIBRARY_PATH / PYTHONPATH 等）
if [ -f "${ASCEND_TOOLKIT_HOME}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_TOOLKIT_HOME}/set_env.sh"
fi

# 兜底：补充库与 Python 路径
export LD_LIBRARY_PATH="${ASCEND_TOOLKIT_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ASCEND_TOOLKIT_HOME}/python/site-packages:${PYTHONPATH:-}"

echo "[setup_env] ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}"
