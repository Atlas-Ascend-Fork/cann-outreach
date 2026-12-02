#!/usr/bin/env bash
# =============================================================================
# check_env.sh —— 检查 CANN 开发/运行环境与构建产物
#
# 用法：
#   bash scripts/check_env.sh
#
# 检查项：
#   1. CANN 工具链路径（ASCEND_HOME_PATH 或默认安装路径）
#   2. NPU 设备是否可访问（npu-smi）
#   3. Host 侧 .so 构建产物是否已生成
# =============================================================================
set -uo pipefail

pass() { echo "[OK]   $1"; }
warn() { echo "[WARN] $1"; }
fail() { echo "[FAIL] $1"; }

echo "================= CANN 环境检查 ================="

# 1. CANN 工具链
if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -d "${ASCEND_HOME_PATH}" ]; then
    pass "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
elif [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
    pass "使用默认工具链路径 /usr/local/Ascend/ascend-toolkit/latest"
else
    fail "未找到 CANN 工具链（ASCEND_HOME_PATH 未设置且默认路径不存在）"
fi

# 2. NPU 设备
if command -v npu-smi >/dev/null 2>&1; then
    if npu-smi info -l >/dev/null 2>&1; then
        pass "npu-smi 可用，已检测到 NPU 设备"
    else
        fail "npu-smi 存在但未检测到 NPU 设备"
    fi
else
    fail "npu-smi 不在 PATH 中（NPU 功能验证将不可用）"
fi

# 3. 构建产物
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if ls "${ROOT_DIR}"/output/libadd_custom*.so >/dev/null 2>&1; then
    pass "Host 侧 .so 已生成："
    ls -1 "${ROOT_DIR}/output/libadd_custom*.so" | sed 's/^/       /'
else
    warn "Host 侧 .so 尚未生成（请先执行 bash build.sh）"
fi

echo "================================================="
