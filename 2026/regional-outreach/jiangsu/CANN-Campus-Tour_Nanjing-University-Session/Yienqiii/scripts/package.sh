#!/bin/bash
# Gcd123 算子打包安装脚本
# 功能: 编译算子工程并安装生成的 .run 安装包到 CANN 算子库
# 用法: sh scripts/package.sh [soc_version]   例如: sh scripts/package.sh ascend910b
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT_DIR=$(dirname "$SCRIPT_DIR")
cd "$ROOT_DIR"

SOC_VERSION=${1:-ascend910b}

# 1. 编译算子工程
sh build.sh "${SOC_VERSION}"

# 2. 查找编译生成的 .run 安装包
RUN_PKG=$(find build_out -name "*.run" | head -n 1)
if [ -z "$RUN_PKG" ]; then
    echo "ERROR: build_out 下未找到 .run 安装包，请检查编译是否成功" >&2
    exit 1
fi
echo "找到安装包: $RUN_PKG"

# 3. 安装到 CANN 自定义算子库
if [ -n "$ASCEND_OPP_PATH" ]; then
    INSTALL_PATH="${ASCEND_OPP_PATH}/vendors/customize"
elif [ -n "$ASCEND_HOME_PATH" ]; then
    INSTALL_PATH="${ASCEND_HOME_PATH}/opp/vendors/customize"
else
    INSTALL_PATH="/usr/local/Ascend/latest/opp/vendors/customize"
fi
echo "安装路径: $INSTALL_PATH"
bash "$RUN_PKG" --prefix="$INSTALL_PATH"

echo "安装完成。运行前请确认已 source CANN 环境，并检查:"
echo "  ls $INSTALL_PATH"
