#!/bin/bash
# gcd123 算子工程环境初始化脚本
# 用法: source scripts/init_env.sh

# 1. 优先加载 CANN 工具包的 set_env.sh
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
        # shellcheck disable=SC1091
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    elif [ -f "${HOME}/Ascend/ascend-toolkit/set_env.sh" ]; then
        # shellcheck disable=SC1091
        source "${HOME}/Ascend/ascend-toolkit/set_env.sh"
    else
        echo "[WARN] 未找到 set_env.sh, 请手动 export ASCEND_HOME_PATH 指向 CANN 安装路径"
    fi
fi

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] ASCEND_HOME_PATH 未设置, 无法继续"
    return 1 2>/dev/null || exit 1
fi

# 2. 补充工具链路径
export ASCEND_HOME_PATH
export PATH=${ASCEND_HOME_PATH}/tools/ccec_compiler/bin:${PATH}
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}
export PYTHONPATH=${ASCEND_HOME_PATH}/python/site-packages:${PYTHONPATH}

echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
