#!/usr/bin/env bash
# 一键编译全部自定义算子
# 用法:
#   bash build.sh                                # 默认 ascend910b1
#   bash build.sh ascend310p                     # 指定型号
#   ASCEND_CANN_PACKAGE_PATH=/path bash build.sh
set -e

SOC_VERSION="${1:-ascend910b1}"
CANN_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

echo "==> SOC_VERSION   : ${SOC_VERSION}"
echo "==> CANN package  : ${CANN_PATH}"

cmake -B build -S . \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}"

cmake --build build -j$(nproc)

echo ""
echo "==> 编译完成，产物在 build/ 目录："
ls -1 build/*.so
# 部署（可选）：
# export ASCEND_CUSTOM_OPP_PATH=$(pwd)/build
