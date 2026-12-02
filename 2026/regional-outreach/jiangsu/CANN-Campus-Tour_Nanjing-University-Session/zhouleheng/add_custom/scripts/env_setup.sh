#!/usr/bin/env bash
# =============================================================================
# CANN 环境准备脚本（需要 source 执行，才能把环境变量带回当前 shell）
#
# 用法:
#   source scripts/env_setup.sh                 # 使用默认芯片 Ascend910B1
#   source scripts/env_setup.sh Ascend910B1     # 指定目标芯片型号
#
# 说明:
#   - 若已 export ASCEND_HOME_PATH，则直接复用；
#   - 否则依次尝试 /usr/local/Ascend/ascend-toolkit/set_env.sh、
#     /usr/local/Ascend/latest/set_env.sh；
#   - 本脚本被 source，因此不使用 set -e，仅做检查并返回非零状态。
# =============================================================================

ADD_CUSTOM_SOC_VERSION="${1:-${ASCEND_SOC_VERSION:-Ascend910B1}}"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for add_custom_setup in /usr/local/Ascend/ascend-toolkit/set_env.sh \
                            /usr/local/Ascend/latest/set_env.sh; do
        if [[ -f "${add_custom_setup}" ]]; then
            # shellcheck disable=SC1090
            source "${add_custom_setup}"
            break
        fi
    done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "${ASCEND_HOME_PATH}/include" ]]; then
    echo "[env_setup] ERROR: 未找到 CANN 开发包，请安装 CANN toolkit 或手工 export ASCEND_HOME_PATH" >&2
    return 1 2>/dev/null || exit 1
fi

export ASCEND_SOC_VERSION="${ADD_CUSTOM_SOC_VERSION}"

echo "[env_setup] ASCEND_HOME_PATH  = ${ASCEND_HOME_PATH}"
echo "[env_setup] ASCEND_SOC_VERSION = ${ASCEND_SOC_VERSION}"
if [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]]; then
    echo "[env_setup] ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}"
fi
if command -v npu-smi >/dev/null 2>&1; then
    echo "[env_setup] 检测到 npu-smi，设备信息可用 'npu-smi info' 查看"
fi
