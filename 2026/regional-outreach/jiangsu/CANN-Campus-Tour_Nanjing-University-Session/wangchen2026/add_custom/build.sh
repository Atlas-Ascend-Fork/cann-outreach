#!/bin/bash
# add_custom 算子工程编译入口脚本
#
# 用法：
#   bash build.sh              # 默认构建目标 ascend910b
#   bash build.sh ascend910c   # 指定其他芯片型号
#
# 前提：已加载 CANN 环境变量（source /usr/local/Ascend/cann/set_env.sh）

set -e

SOC="${1:-ascend910b}"
BUILD_DIR="build"
PARALLEL=$(nproc 2>/dev/null || echo 8)

if [ -z "${ASCEND_HOME_PATH:-}" ] && [ -z "${ASCEND_OPP_PATH:-}" ]; then
    echo "警告: 似乎未加载 CANN 环境变量，请先执行 source /usr/local/Ascend/cann/set_env.sh"
fi

echo "==> 构建目标: ${SOC}"
cmake -S . -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC}"
cmake --build "${BUILD_DIR}" --target binary package --parallel "${PARALLEL}"

echo "==> 编译完成，算子安装包位于 ${BUILD_DIR}/ 目录："
ls -1 "${BUILD_DIR}"/*_opp_*.run 2>/dev/null || echo "    (未找到 *_opp_*.run，请检查上方构建输出)"
