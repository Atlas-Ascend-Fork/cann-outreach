#!/bin/bash
# ============================================================================
# add_custom算子构建入口脚本
#
# 用法:
#   ./build.sh                    # 使用默认CANN路径 /usr/local/Ascend/cann
#   ./build.sh <cann_path>        # 指定CANN安装路径
#   ./build.sh <cann_path> <soc>  # 同时指定构建目标（如ascend910b、ascend310p）
#
# 编译成功后，在build/目录下生成自定义算子安装包custom_opp_*.run
# ============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"

# 1. 确定CANN软件包路径
if [ -n "$1" ]; then
    CANN_PATH="$1"
elif [ -n "$ASCEND_CANN_PACKAGE_PATH" ]; then
    CANN_PATH="$ASCEND_CANN_PACKAGE_PATH"
else
    CANN_PATH="/usr/local/Ascend/cann"
fi
echo "CANN安装路径: $CANN_PATH"

# 2. 加载CANN环境变量
if [ -f "$CANN_PATH/set_env.sh" ]; then
    source "$CANN_PATH/set_env.sh"
fi

# 3. 构建目标（AI处理器系列），需与op_host/add_custom.cpp中AddConfig保持一致
SOC_SERIES=${2:-${SOC_SERIES:-ascend910b}}
echo "构建目标: $SOC_SERIES"

# 4. 配置并编译算子工程
cmake -S . -B build \
    -DASCEND_CANN_PACKAGE_PATH="$CANN_PATH" \
    -DASCEND_SOC_SERIES="$SOC_SERIES"
cmake --build build --target binary package --parallel 8

echo "=========================================="
echo "编译完成，安装包位于: $SCRIPT_DIR/build/"
ls "$SCRIPT_DIR"/build/*.run 2>/dev/null || true
