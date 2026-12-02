#!/usr/bin/env bash
# add_custom 算子构建入口脚本
#
# 用法：
#   bash build.sh                 # 默认目标 SoC 为 Ascend910B
#   SOC_VERSION=Ascend310B bash build.sh
set -e

# 工程根目录（脚本所在目录）
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${PROJECT_ROOT}/build"
SOC_VERSION="${SOC_VERSION:-Ascend910B}"

# 检查 CANN 环境变量
if [ -z "${ASCEND_HOME}" ]; then
    echo "错误：未设置 ASCEND_HOME 环境变量。"
    echo "请先 source CANN 环境脚本，例如："
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

echo "======================================================"
echo " 构建 add_custom 算子"
echo "   ASCEND_HOME = ${ASCEND_HOME}"
echo "   SOC_VERSION = ${SOC_VERSION}"
echo "======================================================"

# 并行任务数
if command -v nproc >/dev/null 2>&1; then
    JOBS="$(nproc)"
elif command -v sysctl >/dev/null 2>&1; then
    JOBS="$(sysctl -n hw.ncpu)"
else
    JOBS=4
fi

# 配置
cmake -S "${PROJECT_ROOT}" -B "${BUILD_DIR}" \
      -DASCEND_HOME="${ASCEND_HOME}" \
      -DSOC_VERSION="${SOC_VERSION}" \
      -DCMAKE_BUILD_TYPE=Release

# 编译
cmake --build "${BUILD_DIR}" -j "${JOBS}"

echo "======================================================"
echo " 构建完成，产物位于：${BUILD_DIR}"
echo "======================================================"
