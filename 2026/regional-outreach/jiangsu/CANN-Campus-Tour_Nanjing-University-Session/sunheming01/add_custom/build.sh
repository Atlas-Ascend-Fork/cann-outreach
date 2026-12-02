#!/bin/bash
# build.sh —— add_custom 算子构建入口
# 用法: bash build.sh [CANN包路径]
# 默认 CANN 包路径: /usr/local/Ascend/ascend-toolkit/latest
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 1. 定位 CANN 包路径（参数 > 环境变量 > 默认安装路径）
CANN_PATH="${1:-${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] CANN package not found: ${CANN_PATH}"
    echo "Usage: bash build.sh /path/to/ascend-toolkit/xx.x"
    exit 1
fi
echo "[INFO] CANN package: ${CANN_PATH}"

# 2. 加载昇腾环境变量
if [ -f "${CANN_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${CANN_PATH}/set_env.sh"
fi

# 3. CMake 配置与编译（产物统一在 build/ 下，交付时删除）
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
      "${SCRIPT_DIR}"
make -j"$(nproc)"

echo "[INFO] Build finished. Artifacts are under: ${BUILD_DIR}"
