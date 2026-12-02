#!/bin/bash
# AddCustom 算子构建入口
# 用法: bash build.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 定位 CANN 软件包路径: 优先级 ASCEND_CANN_PACKAGE_PATH > CANN_TOOLKIT_DIR > 默认安装路径
if [ -z "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    if [ -n "${CANN_TOOLKIT_DIR}" ]; then
        ASCEND_CANN_PACKAGE_PATH="${CANN_TOOLKIT_DIR}"
    elif [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        ASCEND_CANN_PACKAGE_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    else
        echo "错误: 未找到 CANN 软件包, 请通过环境变量 ASCEND_CANN_PACKAGE_PATH 指定路径" >&2
        exit 1
    fi
fi
export ASCEND_CANN_PACKAGE_PATH
echo "使用 CANN 软件包: ${ASCEND_CANN_PACKAGE_PATH}"

BUILD_DIR="${SCRIPT_DIR}/build_out"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}"
cmake --build "${BUILD_DIR}" --target binary -j"$(nproc)"
cmake --build "${BUILD_DIR}" --target package -j"$(nproc)"

echo "构建完成, 产物位于: ${BUILD_DIR}"
echo "自定义算子安装包: ${BUILD_DIR}"/custom_opp_*.run
