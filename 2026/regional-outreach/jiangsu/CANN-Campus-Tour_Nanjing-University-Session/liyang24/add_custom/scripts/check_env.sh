#!/usr/bin/env bash
# =============================================================================
# check_env.sh —— add_custom 构建前环境自检（辅助脚本）
#
# 检查项:
#   1. CANN 环境变量（ASCEND_HOME / CANN_HOME）
#   2. CMake（要求 >= 3.19）
#   3. 昇腾 NPU 设备（编译不需要，运行/验证需要）
#
# 退出码: 0 = 可构建；1 = 环境不满足
# =============================================================================
set -u

echo "=== add_custom 构建环境检查 ==="

fail=0

# 1. CANN 环境
if [ -n "${ASCEND_HOME:-}" ] || [ -n "${CANN_HOME:-}" ]; then
    echo "[OK] 已加载 CANN 环境 (ASCEND_HOME=${ASCEND_HOME:-${CANN_HOME}})"
else
    echo "[WARN] 未检测到 ASCEND_HOME / CANN_HOME"
    echo "       请先执行: source \$ASCEND_HOME/set_env.bash"
    fail=1
fi

# 2. CMake
if command -v cmake >/dev/null 2>&1; then
    echo "[OK] cmake: $(cmake --version | head -n1)"
else
    echo "[FAIL] 未找到 cmake（要求 >= 3.19）"
    fail=1
fi

# 3. NPU 设备
if command -v npu-smi >/dev/null 2>&1 && npu-smi info >/dev/null 2>&1; then
    echo "[OK] 检测到昇腾 NPU 设备"
else
    echo "[WARN] 未检测到可用的昇腾 NPU（编译不需要，运行/验证需要）"
fi

if [ "${fail}" -eq 0 ]; then
    echo "=== 环境检查通过，可以执行 ./build.sh ==="
else
    echo "=== 环境检查未通过，请按上述提示处理 ==="
fi

exit "${fail}"
