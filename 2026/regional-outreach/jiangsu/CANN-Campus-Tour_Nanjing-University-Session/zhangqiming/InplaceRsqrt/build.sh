#!/bin/bash
# InplaceRsqrt 算子构建入口
# 用法:  bash build.sh
# 可选环境变量:
#   ASCEND_SOC_SERIES  目标芯片系列，默认 ascend910b（如 ascend910b6、ascend310p 等）
#   VENDOR_NAME        算子包厂商名，默认 customize
set -e

ASCEND_SOC_SERIES=${ASCEND_SOC_SERIES:-ascend910b}
VENDOR_NAME=${VENDOR_NAME:-customize}
BUILD_DIR=build

cmake -S . -B "${BUILD_DIR}" \
    -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES}" \
    -Dvendor_name="${VENDOR_NAME}"

cmake --build "${BUILD_DIR}" --target binary package --parallel "$(nproc)"

echo ""
echo "Build finished. Outputs are in ${BUILD_DIR}/"
