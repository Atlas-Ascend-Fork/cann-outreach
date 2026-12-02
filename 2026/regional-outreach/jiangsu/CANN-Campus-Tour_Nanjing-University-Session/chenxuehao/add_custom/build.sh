#!/bin/bash
# =============================================================================
# build.sh —— add_custom 算子工程构建入口
#
# 用法：
#   bash build.sh                          # 默认使用 ascend910b
#   ASCEND_COMPUTE_UNIT=ascend310p bash build.sh
#   bash build.sh /path/to/cann/latest     # 显式指定 CANN 路径
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

# 1. 定位 CANN 安装目录（命令行参数 > 环境变量 > 默认路径）。
if [ -n "$1" ]; then
    CANN_PATH="$1"
elif [ -n "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    CANN_PATH="${ASCEND_CANN_PACKAGE_PATH}"
elif [ -n "${ASCEND_HOME_PATH}" ]; then
    CANN_PATH="${ASCEND_HOME_PATH}"
else
    CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] CANN 目录不存在：${CANN_PATH}" >&2
    exit 1
fi

# 2. 加载 CANN 环境变量。
if [ -f "${CANN_PATH}/bin/setenv.bash" ]; then
    # shellcheck disable=SC1090
    source "${CANN_PATH}/bin/setenv.bash"
fi

COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT:-ascend910b}"

echo "[INFO] CANN path       : ${CANN_PATH}"
echo "[INFO] Compute unit    : ${COMPUTE_UNIT}"
echo "[INFO] Build directory : ${BUILD_DIR}"

# 3. CMake 配置。
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
    -DASCEND_COMPUTE_UNIT="${COMPUTE_UNIT}" \
    -Dvendor_name=customize

# 4. 编译并打包 OPP 安装包。
cmake --build "${BUILD_DIR}" --target binary package -j"$(nproc)"

echo "[INFO] 构建完成，安装包位于：${BUILD_DIR}/custom_opp_*.run"
