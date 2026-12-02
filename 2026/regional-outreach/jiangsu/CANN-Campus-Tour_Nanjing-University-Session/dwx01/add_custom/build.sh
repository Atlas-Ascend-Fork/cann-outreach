#!/bin/bash
# =============================================================================
# add_custom 算子构建入口脚本
#
# 用法：
#   ./build.sh                              # 编译 + 打包 + 安装（默认）
#   BUILD_ONLY=1 ./build.sh                 # 仅编译 + 打包，不安装
#   ASCEND_SOC_SERIES=ascend310p3 ./build.sh  # 指定构建目标（AI 处理器系列）
#
# 前置条件：
#   1. 已安装 CANN（默认路径 /usr/local/Ascend/cann，可用 CANN_PACKAGE_DIR 指定）
#   2. 已加载 CANN 环境：
#        source /usr/local/Ascend/cann/set_env.sh
#   3. 已安装 cmake（>= 3.19）
# =============================================================================
set -e

PROJECT_ROOT=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${PROJECT_ROOT}/build"

# ---------------- 1. 环境检查 ----------------
if [ -z "${ASCEND_HOME_PATH}" ] && [ -z "${CANN_PACKAGE_DIR}" ]; then
    echo "[build][ERROR] 未检测到 CANN 环境变量（ASCEND_HOME_PATH / CANN_PACKAGE_DIR 均为空）。"
    echo "请先加载 CANN 环境，例如："
    echo "    source /usr/local/Ascend/cann/set_env.sh"
    exit 1
fi
CANN_DIR="${ASCEND_HOME_PATH:-${CANN_PACKAGE_DIR}}"
SOC_SERIES="${ASCEND_SOC_SERIES:-ascend910b}"
echo "[build] CANN 目录 : ${CANN_DIR}"
echo "[build] 构建目标  : ${SOC_SERIES}"

if ! command -v cmake >/dev/null 2>&1; then
    echo "[build][ERROR] 未找到 cmake，请先安装 cmake（>= 3.19）。"
    exit 1
fi

# ---------------- 2. CMake 配置 ----------------
echo "[build] cmake 配置 ..."
cmake -S "${PROJECT_ROOT}" -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_SERIES}"

# ---------------- 3. 编译 + 打包 ----------------
echo "[build] cmake 编译与打包 ..."
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

# ---------------- 4. 安装 .run 包到 CANN opp 目录 ----------------
if [ "${BUILD_ONLY:-0}" = "1" ]; then
    echo "[build] BUILD_ONLY=1，跳过安装。"
    exit 0
fi

RUN_FILE=$(ls "${BUILD_DIR}"/custom_opp_*.run 2>/dev/null | head -n 1 || true)
if [ -z "${RUN_FILE}" ]; then
    echo "[build][ERROR] 未找到 .run 安装包，请检查打包步骤是否成功。"
    exit 1
fi
echo "[build] 安装算子包: ${RUN_FILE}"
"${RUN_FILE}"

echo "[build] add_custom 算子构建与部署完成。"
echo "        算子部署目录: ${CANN_DIR}/opp/vendors/customize/"
