#!/bin/bash
# =============================================================
# add_custom 算子构建入口脚本
# 用法: ./build.sh
# 前置: 已安装CANN环境；若未执行过 source set_env.sh，脚本会尝试自动加载默认路径
# =============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# 加载CANN环境变量（若尚未加载则尝试默认安装路径）
if [ -z "${ASCEND_HOME}" ] && [ -f "/usr/local/Ascend/latest/bin/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/latest/bin/set_env.sh
fi

# 清理构建目录
rm -rf build

# 配置并构建，生成算子安装包 build/custom_opp_*.run
cmake -S . -B build
cmake --build build --target binary package --parallel 8

echo "================================================"
echo "构建完成，算子安装包: ${SCRIPT_DIR}/build/custom_opp_*.run"
echo "部署命令:    ./build/custom_opp_*.run"
echo "端到端验证:  bash scripts/run_test.sh"
echo "================================================"
