#!/bin/bash
# check_env.sh — 构建前环境自检脚本
# 用法：bash scripts/check_env.sh
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(dirname "${SCRIPT_DIR}")

FAILED=0

echo "=== gcd123 环境自检 ==="

# 1. 检查 CANN 工具链环境变量
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        echo "[WARN] 未设置 ASCEND_HOME_PATH，检测到默认安装路径，请在构建前执行："
        echo "       source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    else
        echo "[WARN] 未检测到 CANN Toolkit 环境（ASCEND_HOME_PATH 为空）。"
        FAILED=1
    fi
else
    echo "[OK]   ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
fi

# 2. 检查关键工具
for tool in cmake gcc bisheng; do
    if command -v "${tool}" >/dev/null 2>&1; then
        echo "[OK]   ${tool}: $(command -v "${tool}")"
    else
        echo "[FAIL] 未找到 ${tool}"
        FAILED=1
    fi
done

# 3. 检查工程文件完整性
for item in op_host op_kernel scripts build.sh CMakeLists.txt README.md; do
    if [ -e "${PROJECT_DIR}/${item}" ]; then
        echo "[OK]   ${item} 存在"
    else
        echo "[FAIL] ${item} 缺失"
        FAILED=1
    fi
done

echo "=== 自检完成 ==="
if [ "${FAILED}" -ne 0 ]; then
    echo "存在未通过项，请先修复环境。"
    exit 1
fi
echo "环境就绪，可执行：bash ${PROJECT_DIR}/build.sh"
