#!/usr/bin/env bash
set -euo pipefail

if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    echo "[ERROR] ASCEND_TOOLKIT_HOME 未设置。请先安装/解压 CANN toolkit 并 export ASCEND_TOOLKIT_HOME=<toolkit 安装路径> 后重试。" >&2
    exit 1
fi

source "${ASCEND_TOOLKIT_HOME}/set_env.sh"

export ASC_DIR="${ASCEND_HOME_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/"

rm -rf build
mkdir -p build
cd build

cmake ..
make -j"$(nproc)"

./mul_test