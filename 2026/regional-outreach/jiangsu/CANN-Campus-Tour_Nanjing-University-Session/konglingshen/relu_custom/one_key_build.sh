#!/bin/bash
# ReluCustom 算子一键构建脚本
# 用法：  bash one_key_build.sh [soc]
# 示例：  bash one_key_build.sh          # 默认 ascend910b
#         bash one_key_build.sh ascend310p3
#
# 流程：msopgen 生成工程脚手架(独立构建目录) -> 覆盖完整代码 -> 编译
# 注意：msopgen 会生成模板版 relu_custom.cpp，若直接生成到本源码目录会覆盖
#       我们的完整代码，因此本脚本生成到独立的 ReluCustom_build/ 再拷贝覆盖。
set -e

SOC=${1:-ascend910b}
CANN_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit}
MSOPGEN=${CANN_PATH}/python/site-packages/bin/msopgen
SRC_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${SRC_DIR}/ReluCustom_build

if [ ! -x "${MSOPGEN}" ]; then
    echo "错误：未找到 msopgen：${MSOPGEN}"
    echo "请确认已安装 CANN 并执行 source \$ASCEND_HOME_PATH/set_env.sh"
    exit 1
fi

echo "==> [1/4] msopgen 生成工程脚手架 (soc=${SOC}) -> ${BUILD_DIR}"
rm -rf "${BUILD_DIR}"
"${MSOPGEN}" gen -i "${SRC_DIR}/relu_custom.json" -c "ai_core-${SOC}" \
    -lan cpp -out "${BUILD_DIR}" -f aclnn

echo "==> [2/4] 覆盖完整代码文件到生成工程"
cp -f "${SRC_DIR}/op_host/relu_custom.cpp"        "${BUILD_DIR}/op_host/relu_custom.cpp"
cp -f "${SRC_DIR}/op_kernel/relu_custom.cpp"      "${BUILD_DIR}/op_kernel/relu_custom.cpp"
cp -f "${SRC_DIR}/op_kernel/relu_custom_tiling.h" "${BUILD_DIR}/op_kernel/relu_custom_tiling.h"
cp -f "${SRC_DIR}/cmake/config.cmake"             "${BUILD_DIR}/cmake/config.cmake"
# 若 soc 非默认，同步替换型号（作用于构建目录内的副本，不改本源码）
if [ "${SOC}" != "ascend910b" ]; then
    sed -i "s/AddConfig(\"ascend910b\")/AddConfig(\"${SOC}\")/" "${BUILD_DIR}/op_host/relu_custom.cpp"
    sed -i "s/ASCEND_COMPUTE_UNIT ascend910b CACHE/ASCEND_COMPUTE_UNIT ${SOC} CACHE/" "${BUILD_DIR}/cmake/config.cmake"
fi

echo "==> [3/4] 编译算子工程"
cd "${BUILD_DIR}"
./build.sh

echo "==> [4/4] 编译完成，产物如下："
ls -l "${BUILD_DIR}/build_out/op_api/include/aclnn_relu_custom.h" || true
ls -l "${BUILD_DIR}/build_out/op_api/lib/libcust_opapi.so"       || true
echo ""
echo "运行测试： bash ${SRC_DIR}/test/build_and_run_test.sh"
