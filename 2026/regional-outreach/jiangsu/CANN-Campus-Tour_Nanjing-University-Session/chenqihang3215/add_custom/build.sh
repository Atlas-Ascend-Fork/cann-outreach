# 编译入口脚本：bash build.sh [SOC_VERSION]
# 用法示例：bash build.sh ascend910b
# 默认目标：ascend910b；可选 ascend310p 等，需与op_host中AddConfig保持一致

set -e
RUNTIME_DIR=$(cd "$(dirname "$0")" && pwd)

SOC_VERSION=${1:-ascend910b}
BUILD_DIR=${RUNTIME_DIR}/build_out

# CANN软件包环境变量，按实际安装路径修改
export ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
export AS_CMAKE_BUILD_TYPE=Release

echo "[INFO] soc_version  = ${SOC_VERSION}"
echo "[INFO] cann package = ${ASCEND_CANN_PACKAGE_PATH}"
echo "[INFO] build dir    = ${BUILD_DIR}"

rm -rf ${BUILD_DIR}
mkdir -p ${BUILD_DIR}

cd ${BUILD_DIR}
cmake .. \
    -DASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} \
    -DSOC_VERSION=${SOC_VERSION} \
    -DENABLE_BINARY_PACKAGE=ON \
    -DCMAKE_BUILD_TYPE=Release

# 编译并打包算子（生成 add_custom_<soc>.run）
make -j$(nproc)

echo "[INFO] Done. Output package is in ${BUILD_DIR}"
