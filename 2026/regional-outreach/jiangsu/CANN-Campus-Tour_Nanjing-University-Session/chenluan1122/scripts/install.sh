#!/bin/bash
#
# install.sh - 安装 AddCustom 自定义算子包
#
# 用法:
#   ./scripts/install.sh [run包路径]
#
# 不指定路径时，自动查找 build_out 目录下最新的 custom_opp_*.run 包。
# 安装完成后，算子部署到 $ASCEND_OPP_PATH/vendors/customize/。
#

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# 定位 .run 包
RUN_PKG=""
if [ -n "$1" ]; then
    RUN_PKG="$1"
else
    BUILD_OUT_DIR="${PROJECT_ROOT}/build_out"
    RUN_PKG="$(ls -t "${BUILD_OUT_DIR}"/custom_opp_*.run 2>/dev/null | head -n 1)"
fi

if [ -z "${RUN_PKG}" ] || [ ! -f "${RUN_PKG}" ]; then
    echo "错误: 未找到 .run 算子包。"
    echo "请先编译生成算子包 (cd ${PROJECT_ROOT} && ./build.sh)，或显式指定 run 包路径:"
    echo "  ./scripts/install.sh /path/to/custom_opp_*.run"
    exit 1
fi

if [ -z "${ASCEND_OPP_PATH}" ]; then
    echo "错误: ASCEND_OPP_PATH 未设置，请先 source CANN 环境:"
    echo "  source /usr/local/Ascend/cann/set_env.sh"
    exit 1
fi

echo "正在安装算子包: ${RUN_PKG}"
bash "${RUN_PKG}"

echo ""
echo "安装完成，算子已部署到: ${ASCEND_OPP_PATH}/vendors/customize/"
echo "请设置单算子 API 库路径:"
echo "  export LD_LIBRARY_PATH=\${ASCEND_OPP_PATH}/vendors/customize/op_api/lib/:\$LD_LIBRARY_PATH"
