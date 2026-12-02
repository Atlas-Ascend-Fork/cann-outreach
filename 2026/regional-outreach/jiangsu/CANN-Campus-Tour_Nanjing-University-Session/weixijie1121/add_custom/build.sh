#!/usr/bin/env bash
# add_custom 算子构建入口
# 用法:
#   bash build.sh [ASCEND_CANN_PACKAGE_PATH] [SOC_VERSION]
# 示例:
#   bash build.sh                                          # 使用默认 CANN 路径与 SoC
#   bash build.sh /usr/local/Ascend/ascend-toolkit/latest ascend910b
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

# CANN 开发包安装路径（按实际环境修改，或通过环境变量 ASCEND_CANN_PACKAGE_PATH 指定）
CANN_PATH="${1:-${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
# 目标芯片型号，可选 ascend910b / ascend910 等（按实际环境修改）
SOC_VERSION="${2:-${SOC_VERSION:-ascend910b}}"

echo "[INFO] CANN package path : ${CANN_PATH}"
echo "[INFO] SOC version        : ${SOC_VERSION}"
echo "[INFO] build output       : ${BUILD_DIR}"

cmake -B "${BUILD_DIR}" \
      -S "${SCRIPT_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
      -DSOC_VERSION="${SOC_VERSION}"

cmake --build "${BUILD_DIR}" -j8

echo "[INFO] build finished. Artifacts are under ${BUILD_DIR}"
