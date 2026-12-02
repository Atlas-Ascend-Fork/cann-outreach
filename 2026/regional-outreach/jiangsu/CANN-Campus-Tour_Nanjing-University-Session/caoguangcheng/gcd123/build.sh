#!/bin/bash
# ======================================================================
# gcd123 算子构建入口
#
# 用法：
#   bash build.sh                          # 默认 SoC：Ascend910B4
#   SOC_VERSION=Ascend310P3 bash build.sh  # 指定 SoC 型号
#
# 说明：
#   - Host 侧由 CMake 编译为 libgcd123_host.so
#   - Kernel 侧由 CMake 调用 ccec 交叉编译为 gcd123.o
#   - 编译产物统一输出到 build/dist/（build/ 为生成目录，不随工程交付）
# ======================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# CANN 开发包路径
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    else
        echo "[ERROR] ASCEND_HOME_PATH not set and default path not found."
        echo "        Please: source <cann-install-dir>/set_env.sh"
        exit 1
    fi
fi
export ASCEND_HOME_PATH
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

if [ -z "${SOC_VERSION}" ]; then
    SOC_VERSION=Ascend910B4
fi
echo "[INFO] SOC_VERSION = ${SOC_VERSION}"

cd "${SCRIPT_DIR}"

echo "[INFO] Step 1/2: configuring and building host side (cmake)..."
cmake -B build -S .
cmake --build build -j$(nproc)

echo "[INFO] Step 2/2: done."
echo "[INFO] Build artifacts:"
ls -l build/dist/

echo "[INFO] Build succeeded."
