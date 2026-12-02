#!/usr/bin/env bash
# ============================================================
# atanh 自定义算子构建入口
# 用法:
#   ./build.sh
# 可选环境变量:
#   ASCEND_HOME_PATH  CANN 工具链安装目录
#   SOC               目标芯片（默认 ascend910b）
#   BUILD_TYPE        构建类型（默认 Release）
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
SOC="${SOC:-ascend910b}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
JOBS="$(nproc 2>/dev/null || echo 4)"

echo "[build] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "[build] SOC = ${SOC}"
echo "[build] BUILD_TYPE = ${BUILD_TYPE}"

if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[build][error] 未找到 CANN 工具链目录: ${ASCEND_HOME_PATH}" >&2
    echo "[build][error] 请 export ASCEND_HOME_PATH 指向 CANN 工具链安装目录" >&2
    exit 1
fi

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
    -DSOC="${SOC}"

cmake --build "${BUILD_DIR}" -j "${JOBS}"

echo "[build] done, 构建产物位于: ${BUILD_DIR}/output"
