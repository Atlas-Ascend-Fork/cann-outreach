#!/bin/bash
# =============================================================================
# add_custom 算子部署脚本（辅助脚本）
#
# 功能: 将 build.sh 编译生成的 .run 算子安装包部署到 CANN 目录
#       （$ASCEND_OPP_PATH/vendors/customize/ 下）。
#
# 前置条件: 已执行 ./build.sh 编译成功
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${PROJECT_DIR}/build"

if ! ls "${BUILD_DIR}"/*_opp_*.run >/dev/null 2>&1; then
    echo "错误: 未在 ${BUILD_DIR} 下找到 .run 算子安装包，请先执行 ./build.sh"
    exit 1
fi

for pkg in "${BUILD_DIR}"/*_opp_*.run; do
    chmod +x "${pkg}"
    echo ">>> 正在部署: ${pkg}"
    "${pkg}"
done

echo ""
echo ">>> 部署完成！算子已安装到 \$ASCEND_OPP_PATH/vendors/customize/ 下。"
echo ">>> 提示: 调用前需设置单算子 API 库路径:"
echo "    export LD_LIBRARY_PATH=\$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:\$LD_LIBRARY_PATH"
