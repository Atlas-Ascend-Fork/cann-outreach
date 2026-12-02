#!/bin/bash
# =============================================================================
# add_custom 算子包 —— 安装（部署）脚本
#
# 功能：将编译产物 .run 算子包安装到 CANN 的 vendors 目录，
#       并给出 op_api 单算子 API 库的 LD_LIBRARY_PATH 设置提示。
#
# 用法：
#   ./scripts/install.sh [path/to/custom_opp_*.run]
#   （不传参数时，默认在本工程 build/ 目录下查找 .run 包）
#
# 前置：请先在工程根目录执行 ./build.sh 生成 .run 安装包。
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

# ---- 定位 .run 安装包 ----
RUN_PKG="$1"
if [ -z "${RUN_PKG}" ]; then
    RUN_PKG="$(ls -1 "${PROJECT_DIR}"/build/*.run 2>/dev/null | head -n 1)"
fi
if [ -z "${RUN_PKG}" ] || [ ! -f "${RUN_PKG}" ]; then
    echo "[install.sh] 错误: 未找到算子安装包 (.run)。"
    echo "             请先在工程根目录执行 ./build.sh 生成，或显式传入 .run 路径。"
    exit 1
fi

# ---- 执行安装 ----
echo "[install.sh] 安装算子包: ${RUN_PKG}"
chmod +x "${RUN_PKG}"
bash "${RUN_PKG}"

# ---- 提示 ----
VENDOR_DIR="${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}/vendors/customize"
echo ""
echo "[install.sh] 安装完成。算子已部署到: ${VENDOR_DIR}"
echo "请设置单算子 API 库路径（可写入 ~/.bashrc）："
echo "  export LD_LIBRARY_PATH=${VENDOR_DIR}/op_api/lib/:\$LD_LIBRARY_PATH"
