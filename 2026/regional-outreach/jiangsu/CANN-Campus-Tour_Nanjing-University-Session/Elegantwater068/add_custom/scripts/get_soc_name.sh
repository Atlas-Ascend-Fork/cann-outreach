#!/bin/bash
# =============================================================================
# get_soc_name.sh
# 获取当前 Ascend 设备的 SoC 名称（如 Ascend910B1、Ascend310P3）。
# 优先从 npu-smi 读取，回退为默认值。
#
# 用法：
#   bash scripts/get_soc_name.sh
# 输出：
#   单行 SoC 名称
# =============================================================================

set -o pipefail

# 1. 优先尝试通过 npu-smi 读取实际设备的 SoC 名称
if command -v npu-smi &>/dev/null; then
    SOC_NAME="$(npu-smi info 2>/dev/null | grep -i 'Soc' | awk -F'Soc' '{print $2}' | awk '{print $1}' | tr -d '[:space:]' | head -n 1)"
    if [ -n "${SOC_NAME}" ]; then
        echo "${SOC_NAME}"
        exit 0
    fi
fi

# 2. 回退：根据 CANN 路径中的 toolkit 目录推断（尽力而为）
if [ -n "${ASCEND_TOOLKIT_HOME}" ] && [ -f "${ASCEND_TOOLKIT_HOME}/include/ascendc/kernel_operator.h" ]; then
    # 无法精确识别时给出默认 SoC（训练卡 910B 系列最常见）
    echo "Ascend910B1"
    exit 0
fi

# 3. 最终默认值
echo "Ascend910B1"
