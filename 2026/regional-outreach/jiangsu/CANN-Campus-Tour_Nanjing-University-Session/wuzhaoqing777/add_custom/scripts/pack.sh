#!/usr/bin/env bash
# =============================================================================
# add_custom 算子 —— 打包脚本
# 将构建产物打包为 CANN 自定义算子包（.tgz），并给出安装 / 部署指引。
#
# 用法：
#   ./pack.sh [BUILD_DIR]
#     BUILD_DIR  构建输出目录，默认 ./build（相对路径按工程根目录解析）
#
# 输出：算子包生成于工程根目录，文件名 ${OP_NAME}_op_${OP_VERSION}.tgz
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"

# 加载版本 / 算子信息
# shellcheck source=build_info.sh
source "${SCRIPT_DIR}/build_info.sh"

BUILD_DIR="${1:-build}"
# 相对路径按工程根目录解析为绝对路径
case "${BUILD_DIR}" in
    /*) ABS_BUILD="${BUILD_DIR}" ;;
    *)  ABS_BUILD="${PROJECT_ROOT}/${BUILD_DIR}" ;;
esac

PKG_NAME="${OP_NAME}_op_${OP_VERSION}.tgz"

if [ ! -d "${ABS_BUILD}" ]; then
    echo "[ERROR] 构建目录不存在: ${ABS_BUILD}。请先执行 ./build.sh 完成构建。"
    exit 1
fi

# 打包构建产物为算子包（输出到工程根目录）
tar -czf "${PROJECT_ROOT}/${PKG_NAME}" -C "${ABS_BUILD}" .

echo "==================================================================="
echo " 算子包已生成: ${PROJECT_ROOT}/${PKG_NAME}"
echo " 部署方式（任选其一）："
echo "   1. 拷贝到昇腾服务器 \$ASCEND_TOOLKIT_HOME/opp/pkgs/ 目录后重启服务"
echo "   2. 使用 CANN 提供的算子安装命令（如 operator_install）进行安装"
echo "==================================================================="
