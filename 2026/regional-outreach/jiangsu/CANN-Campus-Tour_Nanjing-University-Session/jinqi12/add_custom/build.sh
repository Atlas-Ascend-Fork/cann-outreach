#!/bin/bash
# add_custom 算子构建入口脚本
# 用法: ./build.sh [N2 N1]
# 说明: 请在已安装 CANN Toolkit 的昇腾环境下执行

set -e

# CANN 包安装路径，按实际环境修改，默认为 /usr/local/Ascend
if [ -z "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    ASCEND_CANN_PACKAGE_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    export ASCEND_CANN_PACKAGE_PATH
fi

BUILD_DIR="build"
OP_HOST_DIR="op_host"
OP_KERNEL_DIR="op_kernel"

echo "[INFO] CANN package path: ${ASCEND_CANN_PACKAGE_PATH}"

# 1. 编译 Kernel 侧 (AI Core)
echo "[INFO] Building kernel..."
if [ ! -d "${BUILD_DIR}" ]; then
    mkdir -p "${BUILD_DIR}"
fi
cd "${BUILD_DIR}"
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}"
make -j$(nproc)
cd ..

# 2. 编译 Host 侧算子库
echo "[INFO] Building op host..."
bash "${ASCEND_CANN_PACKAGE_PATH}/bin/cust_make" \
    -s "$(pwd)" \
    -t "${ASCEND_CANN_PACKAGE_PATH}" || true

echo "[INFO] Build finished."
echo "[INFO] Optional: run 'python3 scripts/run_test.py 8 16' to generate test data and verify."
