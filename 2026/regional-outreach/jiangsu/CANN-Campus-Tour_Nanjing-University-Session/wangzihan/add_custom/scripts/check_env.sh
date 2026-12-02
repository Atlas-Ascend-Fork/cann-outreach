#!/usr/bin/env bash
# =============================================================================
# add_custom 算子运行环境检查脚本
# 检查 CANN 环境变量、关键路径与硬件信息是否就绪。
#
# 用法: bash scripts/check_env.sh
# =============================================================================
set -uo pipefail

FAIL=0

check() {
    local name="$1"
    local value="$2"
    if [[ -z "${value}" ]]; then
        echo "[FAIL] ${name}: 未设置"
        FAIL=1
    else
        echo "[ OK ] ${name}: ${value}"
    fi
}

echo "===== add_custom 环境检查 ====="
check "ASCEND_HOME" "${ASCEND_HOME:-}"
check "ASCEND_TOOLKIT_HOME" "${ASCEND_TOOLKIT_HOME:-}"
check "CANNCITE_HOME" "${CANNCITE_HOME:-}"
check "ASCEND_AICPU_LIB_PATH" "${ASCEND_AICPU_LIB_PATH:-}"
check "PYTHONPATH (含 torch_npu)" "$(echo "${PYTHONPATH:-}" | grep -o 'torch_npu' | head -n1)"

# 检查 toolkit set_env.sh 是否存在
TOOLKIT_SET_ENV="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit}/set_env.sh"
if [[ -f "${TOOLKIT_SET_ENV}" ]]; then
    echo "[ OK ] set_env.sh : ${TOOLKIT_SET_ENV}"
else
    echo "[FAIL] set_env.sh : 未找到 ${TOOLKIT_SET_ENV}"
    FAIL=1
fi

# 检查 Python 与 torch_npu（如已安装）
if command -v python3 >/dev/null 2>&1; then
    echo "[ OK ] python3    : $(python3 --version 2>&1)"
    if python3 -c "import torch_npu" >/dev/null 2>&1; then
        echo "[ OK ] torch_npu  : 已安装"
    else
        echo "[WARN] torch_npu  : 未安装（可选，验证脚本需要）"
    fi
else
    echo "[WARN] python3    : 未找到（验证脚本需要）"
fi

# 检查 NPU 设备（npu-smi，若存在）
if command -v npu-smi >/dev/null 2>&1; then
    echo "----- NPU 设备 -----"
    npu-smi info -l || echo "[WARN] npu-smi 查询失败"
else
    echo "[WARN] npu-smi    : 未找到（无法查询 NPU 设备）"
fi

echo "================================"
if [[ "${FAIL}" -eq 0 ]]; then
    echo "环境检查通过。"
else
    echo "环境检查未通过：请先执行 source <toolkit>/set_env.sh 加载 CANN 环境。"
    exit 1
fi
