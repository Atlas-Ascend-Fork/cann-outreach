#!/bin/bash
# gcd123 算子构建入口脚本
# 用法: ./build.sh
# 说明: 依赖 CANN 环境 (需先执行 source /usr/local/Ascend/ascend-toolkit/set_env.sh
#       并 export ASCEND_HOME_PATH, 或直接 source scripts/init_env.sh)
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 1. 环境检查
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[INFO] 未检测到 ASCEND_HOME_PATH, 尝试加载 CANN 环境..."
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/scripts/init_env.sh"
fi

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] ASCEND_HOME_PATH 未设置, 请先执行:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

# 2. CMake 构建
BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake "${SCRIPT_DIR}"
make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

# 3. 产物检查
for f in "${BUILD_DIR}/gcd123_kernel.o" "${BUILD_DIR}/libgcd123_op_host.so"; do
    if [ ! -f "${f}" ]; then
        echo "[ERROR] 构建产物缺失: ${f}"
        exit 1
    fi
done

echo "[INFO] 构建完成, 产物:"
ls -l "${BUILD_DIR}/gcd123_kernel.o" "${BUILD_DIR}/libgcd123_op_host.so"
