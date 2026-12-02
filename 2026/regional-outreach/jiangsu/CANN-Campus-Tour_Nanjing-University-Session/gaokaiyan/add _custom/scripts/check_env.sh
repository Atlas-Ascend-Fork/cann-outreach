#!/usr/bin/env bash
# =============================================================================
# add_custom 算子 —— 环境检查脚本（辅助）
# 检查 CANN / 编译工具 / torch、torch_npu 等依赖是否就绪，输出环境摘要。
# 用法: bash scripts/check_env.sh
# =============================================================================
set -uo pipefail

echo "================= add_custom 算子环境检查 ================="

# 1. CANN 环境
if [ -n "${ASCEND_HOME_PATH:-}" ]; then
    echo "[CANN] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
    if [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
        echo "[CANN] 检测到 set_env.sh"
    else
        echo "[CANN] 警告: 未找到 set_env.sh"
    fi
else
    echo "[CANN] 警告: ASCEND_HOME_PATH 未设置。"
    echo "       可尝试: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

# 2. 编译工具
for tool in cmake g++ python3; do
    if command -v "${tool}" >/dev/null 2>&1; then
        echo "[tool] ${tool}: $(command -v "${tool}")"
    else
        echo "[tool] ${tool}: 未找到"
    fi
done

# 3. python 依赖（torch / torch_npu）
python3 - <<'PY' || true
import importlib.util as u
for m in ("torch", "torch_npu", "numpy"):
    print(f"[py] {m}:", "OK" if u.find_spec(m) else "未安装")
PY

echo "================= 环境检查完成 ================="
