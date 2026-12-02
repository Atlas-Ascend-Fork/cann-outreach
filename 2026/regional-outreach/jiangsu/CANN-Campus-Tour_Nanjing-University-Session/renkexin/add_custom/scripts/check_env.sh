#!/usr/bin/env bash
# =============================================================================
# 环境检查脚本：确认 CANN 环境、版本与 NPU 设备是否就绪
#
# 用法： ./scripts/check_env.sh
# =============================================================================
set -uo pipefail

echo "==================== CANN 环境检查 ===================="

# 1. CANN_HOME
if [[ -n "${CANN_HOME:-}" ]]; then
    echo "[OK]   CANN_HOME = ${CANN_HOME}"
else
    echo "[WARN] 未设置 CANN_HOME，请先执行：source <ascend-toolkit>/set_env.sh"
fi

# 2. CANN 版本
if [[ -n "${CANN_HOME:-}" && -f "${CANN_HOME}/version.info" ]]; then
    echo "[INFO] CANN 版本信息（version.info 前 20 行）："
    head -n 20 "${CANN_HOME}/version.info"
fi

# 3. ascend-toolkit 关键目录
for d in include lib64 ops; do
    p="${CANN_HOME:-/nonexist}/ascend-toolkit/latest/${d}"
    if [[ -d "$p" ]]; then
        echo "[OK]   存在 ${p}"
    else
        echo "[WARN] 缺少 ${p}（如使用非 latest 路径，请自行核对）"
    fi
done

# 4. NPU 设备
if command -v npu-smi >/dev/null 2>&1; then
    echo "[INFO] npu-smi 设备信息："
    npu-smi info || echo "[WARN] npu-smi info 执行失败"
else
    echo "[WARN] 未找到 npu-smi（可能无 NPU 设备或不在 PATH）"
fi

echo "==================== 检查完成 ===================="
