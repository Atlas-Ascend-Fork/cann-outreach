#!/usr/bin/env bash
# ============================================================================
# build.sh - 编译 add_custom Ascend C 自定义算子
#
# 用法:
#   1. 先加载 CANN 环境变量:
#      source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
#      (或通过 source ~/Ascend/ascend-toolkit/set_env.sh 按实际安装路径)
#   2. bash build.sh
#
# 输出:
#   build/add_custom.o   (算子 kernel 目标文件，可被 TBE/GE 框架加载)
# ============================================================================
set -euo pipefail

# 定位 CCEC 编译器（Ascend C 编译器）
ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
CCEC="${ASCEND_HOME}/compiler/ccec_compiler/bin/ccec"

if [[ ! -x "${CCEC}" ]]; then
    echo "[错误] 找不到 CCEC 编译器: ${CCEC}" >&2
    echo "       请先执行: source ${ASCEND_HOME}/set_env.sh" >&2
    exit 1
fi

mkdir -p build

echo "编译器: ${CCEC}"
"${CCEC}" add_custom.cpp -o build/add_custom.o --std=c++17 --device=ascend

echo "[完成] 编译成功: build/add_custom.o"
