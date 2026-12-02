#!/bin/bash
# ============================================================================
# AddCustom（add_custom）算子工程编译入口脚本
#
# 用法:
#   ./build.sh          编译并打包算子
#   ./build.sh clean    清理 build 目录
#
# 前置条件: 已加载 CANN 环境变量，或 CANN_PATH 与实际安装路径一致
# ============================================================================

# CANN 软件包安装路径（请按实际环境修改）
CANN_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}

# 加载 CANN 环境变量
if [ -f "${CANN_PATH}/set_env.sh" ]; then
    source "${CANN_PATH}/set_env.sh"
else
    echo "警告: 未找到 ${CANN_PATH}/set_env.sh，请确认已加载 CANN 环境变量"
fi

# 清理构建目录
if [ "$1" == "clean" ]; then
    rm -rf build
    echo "清理完成"
    exit 0
fi

# 编译
cmake -S . -B build
if [ $? -ne 0 ]; then
    echo "错误: cmake 配置失败"
    exit 1
fi

cmake --build build --target binary package --parallel 8
if [ $? -ne 0 ]; then
    echo "错误: 编译失败"
    exit 1
fi

echo "============================================================"
echo "编译成功，产物位于 build/ 目录。"
echo "下一步: 部署算子包"
echo "  ./build/custom_opp_*.run"
echo "============================================================"
