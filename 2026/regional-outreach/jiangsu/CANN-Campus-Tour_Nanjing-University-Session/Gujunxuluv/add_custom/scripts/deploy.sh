#!/bin/bash
# ============================================================================
# 部署 add_custom 算子 run 包到 CANN 环境
#
# 前置：已执行 ./build.sh，build_out/ 下存在 custom_opp_*.run
# 用法：bash scripts/deploy.sh [install_path]
#   install_path 默认为 $ASCEND_OPP_PATH（或 CANN 安装目录下的 opp）
# ============================================================================
set -e
script_path=$(cd "$(dirname "$0")/.." && pwd)
BUILD_OUT="$script_path/build_out"

if [ ! -d "$BUILD_OUT" ]; then
    echo "[ERROR] 未找到 $BUILD_OUT，请先执行 ./build.sh"
    exit 1
fi

run_pkg=$(ls "$BUILD_OUT"/custom_opp_*.run 2>/dev/null | head -n1)
if [ -z "$run_pkg" ]; then
    echo "[ERROR] 未在 $BUILD_OUT 中找到 custom_opp_*.run，请确认 ./build.sh 已执行成功"
    exit 1
fi

install_path="$1"
if [ -z "$install_path" ]; then
    if [ -n "$ASCEND_OPP_PATH" ] && [ -d "$ASCEND_OPP_PATH" ]; then
        install_path="$ASCEND_OPP_PATH"
    elif [ -n "$ASCEND_HOME_PATH" ] && [ -d "$ASCEND_HOME_PATH" ]; then
        install_path="$ASCEND_HOME_PATH/opp"
    else
        install_path="/usr/local/Ascend/cann/opp"
    fi
fi

echo "[INFO] 执行: $run_pkg --install-path=$install_path"
"$run_pkg" --install-path="$install_path"

echo "[INFO] 部署完成。部署目录结构："
echo "       $install_path/vendors/customize/"
echo "       ├── op_api      aclnn 单算子接口（aclnn_add_custom.h、libcust_opapi.so）"
echo "       ├── op_impl     Kernel 二进制（.o）与 Tiling 动态库"
echo "       ├── op_proto    算子原型动态库"
echo "       └── scripts     算子包维护脚本"
echo "[INFO] 调用 aclnn 单算子接口前请设置："
echo "       export LD_LIBRARY_PATH=$install_path/vendors/customize/op_api/lib:\$LD_LIBRARY_PATH"
echo "       （头文件路径: $install_path/vendors/customize/op_api/include）"
