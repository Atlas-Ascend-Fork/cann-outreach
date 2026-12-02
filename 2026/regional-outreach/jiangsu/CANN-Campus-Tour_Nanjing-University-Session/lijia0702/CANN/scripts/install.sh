#!/bin/bash
# ============================================================
# add_custom 算子包安装脚本
#
# 用法:
#   ./install.sh [BUILD_DIR]
#     BUILD_DIR : 存放 custom_opp_*.run 的目录，默认 <工程根目录>/build
#
# 作用:
#   1. 执行算子包 .run 安装程序，将算子库部署到
#      $ASCEND_OPP_PATH/vendors/customize/
#   2. 将单算子 API 库路径加入当前会话 LD_LIBRARY_PATH
# ============================================================

set -e

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
BUILD_DIR=${1:-${ROOT_DIR}/build}
OPP_ROOT=${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}

PKG=$(ls "${BUILD_DIR}"/custom_opp_*.run 2>/dev/null | head -n 1)
if [ -z "${PKG}" ]; then
    echo "ERROR: ${BUILD_DIR} 下未找到 custom_opp_*.run，请先执行 build.sh"
    exit 1
fi

echo "==================== 安装算子包 ===================="
bash "${PKG}"

export LD_LIBRARY_PATH="${OPP_ROOT}/vendors/customize/op_api/lib:${LD_LIBRARY_PATH}"
echo ""
echo "安装完成，算子已部署到: ${OPP_ROOT}/vendors/customize/"
echo "当前会话 LD_LIBRARY_PATH 已包含: ${OPP_ROOT}/vendors/customize/op_api/lib"
echo "如需持久化，请将上述 export 语句加入 CANN 的 set_env.sh 或 ~/.bashrc"
