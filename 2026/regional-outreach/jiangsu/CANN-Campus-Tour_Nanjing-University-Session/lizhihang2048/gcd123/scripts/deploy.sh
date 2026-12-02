#!/bin/bash
# ============================================================================
# Gcd123 算子包部署脚本
#
# 用法：./scripts/deploy.sh [安装路径]
#   默认部署到 /usr/local/Ascend/cann/opp/vendors/customize
# 部署后按提示设置 LD_LIBRARY_PATH 即可调用单算子 API（aclnnGcd123）。
# ============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
RUN_PKG=$(ls "${SCRIPT_DIR}"/../build_out/custom_opp_*.run 2>/dev/null | head -n 1)

if [ -z "${RUN_PKG}" ]; then
    echo "[ERROR] build_out/ 下未找到算子安装包（custom_opp_*.run），请先执行 ./build.sh"
    exit 1
fi

INSTALL_PATH=${1:-/usr/local/Ascend/cann/opp/vendors/customize}
chmod +x "${RUN_PKG}"
"${RUN_PKG}" --install-path="${INSTALL_PATH}"

echo "deploy done. 请设置算子 API 库路径："
echo "  export LD_LIBRARY_PATH=${INSTALL_PATH}/op_api/lib:\${LD_LIBRARY_PATH}"
