#!/bin/bash
# 环境自检脚本：检查 CANN 环境变量与依赖工具是否就绪
# 用法: bash scripts/env_check.sh

set -e

fail=0

check_cmd() {
    if command -v "$1" >/dev/null 2>&1; then
        echo "[OK] 命令 $1: $(command -v "$1")"
    else
        echo "[FAIL] 未找到命令 $1"
        fail=1
    fi
}

check_env() {
    if [ -n "${1:-}" ] && [ -d "$1" ]; then
        echo "[OK] 环境变量 $2 = $1"
    else
        echo "[FAIL] 环境变量 $2 未设置或目录不存在"
        fail=1
    fi
}

check_env "${ASCEND_HOME_PATH:-}" "ASCEND_HOME_PATH"
check_env "${ASCEND_CANN_PACKAGE_PATH:-}" "ASCEND_CANN_PACKAGE_PATH"
check_env "${CANN_COMPILER_PATH:-}" "CANN_COMPILER_PATH"

check_cmd cmake
check_cmd python3
check_cmd ccec

python3 -c "import numpy" 2>/dev/null && echo "[OK] python3 numpy 可用" || { echo "[FAIL] numpy 未安装"; fail=1; }

if [ "$fail" -eq 0 ]; then
    echo "环境检查通过"
else
    echo "环境检查未通过，请先 source CANN 的 set_env.sh"
    exit 1
fi
