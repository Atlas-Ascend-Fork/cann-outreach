#!/bin/bash
# 辅助脚本：检查 AddCustom 算子的编译 / 运行环境
# 用法: bash scripts/env_check.sh

echo "=== AddCustom 算子环境检查 ==="

# 1. 检查 CANN
CANN_INSTALL_PATH=${CANN_INSTALL_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
if [ -f "${CANN_INSTALL_PATH}/set_env.sh" ]; then
    echo "[OK] CANN 路径存在: ${CANN_INSTALL_PATH}"
else
    echo "[FAIL] 未找到 CANN (set_env.sh 不存在)。请设置 CANN_INSTALL_PATH。"
fi

# 2. 检查昇腾 AI 处理器
if command -v npu-smi > /dev/null 2>&1; then
    echo "[OK] 检测到昇腾处理器 (npu-smi):"
    npu-smi info | head -n 15
else
    echo "[WARN] 未检测到 npu-smi，请确认已安装驱动且存在昇腾卡。"
fi

# 3. 检查 cmake
if command -v cmake > /dev/null 2>&1; then
    echo "[OK] cmake: $(cmake --version | head -n 1)"
else
    echo "[FAIL] 未找到 cmake，请先安装。"
fi

echo "=== 环境检查结束 ==="
