#!/bin/bash
# ============================================================================
# atanh 算子构建入口
# 用法:  bash build.sh
# 环境变量:
#   ASCEND_HOME_PATH  CANN 安装目录（默认 /usr/local/Ascend/ascend-toolkit/latest）
#   SOC_VERSION       目标芯片型号（默认 ascend910b1）
# ============================================================================
set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build_out"

# ---------- 环境 ----------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    export ASCEND_HOME_PATH
fi
if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 工具链目录: ${ASCEND_HOME_PATH}"
    echo "        请先 source CANN 环境脚本: source ${ASCEND_HOME_PATH}/../set_env.sh"
    exit 1
fi
export SOC_VERSION=${SOC_VERSION:-ascend910b1}

echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "[INFO] SOC_VERSION       = ${SOC_VERSION}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

# ---------- 构建入口：Host 侧 + Kernel 侧 ----------
cd "${ROOT_DIR}"
if command -v cmake >/dev/null 2>&1; then
    cmake -B "${BUILD_DIR}" -S "${ROOT_DIR}" \
        -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
        -DSOC_VERSION="${SOC_VERSION}"
    cmake --build "${BUILD_DIR}" -j8
else
    echo "[WARN] 未检测到 cmake，直接使用脚本方式编译"
    bash "${ROOT_DIR}/scripts/build_kernel.sh"
fi

echo "[INFO] 构建完成，产物目录: ${BUILD_DIR}"
