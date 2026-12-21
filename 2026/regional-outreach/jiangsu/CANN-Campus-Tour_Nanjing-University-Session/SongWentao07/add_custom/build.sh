#!/bin/bash
# -*- coding: utf-8 -*-
"""
add_custom 算子构建脚本

该脚本用于编译 add_custom 算子，包括：
1. 检查编译环境
2. 配置 CMake 构建系统
3. 编译 Host 侧代码
4. 编译 Kernel 侧代码
5. 打包算子

使用方法:
    ./build.sh [选项]

选项:
    --build-dir <path>    构建目录路径 (默认: ./build)
    --install-dir <path>  安装目录路径 (默认: ./install)
    --clean                清理构建目录后重新编译
    --debug                编译调试版本
    -h, --help            显示帮助信息
"""

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 默认参数
BUILD_DIR="./build"
INSTALL_DIR="./install"
CLEAN_BUILD=false
DEBUG_BUILD=false

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --install-dir)
            INSTALL_DIR="$2"
            shift 2
            ;;
        --clean)
            CLEAN_BUILD=true
            shift
            ;;
        --debug)
            DEBUG_BUILD=true
            shift
            ;;
        -h|--help)
            echo "用法: $0 [--build-dir <path>] [--install-dir <path>] [--clean] [--debug]"
            echo ""
            echo "选项:"
            echo "  --build-dir      构建目录路径 (默认: ./build)"
            echo "  --install-dir    安装目录路径 (默认: ./install)"
            echo "  --clean          清理构建目录后重新编译"
            echo "  --debug          编译调试版本"
            echo "  -h, --help      显示帮助信息"
            exit 0
            ;;
        *)
            echo "错误: 未知参数 '$1'"
            exit 1
            ;;
    esac
done

# 打印构建配置
echo "========================================"
echo "add_custom 算子构建"
echo "========================================"
echo "构建目录: $BUILD_DIR"
echo "安装目录: $INSTALL_DIR"
echo "清理构建: $CLEAN_BUILD"
echo "调试版本: $DEBUG_BUILD"
echo ""

# 1. 检查编译环境
echo "[1/5] 检查编译环境..."

# 检查 CANN 工具包
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo -e "${RED}错误: 未设置 ASCEND_HOME_PATH 环境变量${NC}"
    echo "请先运行: source scripts/setup_env.sh"
    exit 1
fi

if [ ! -d "$ASCEND_HOME_PATH" ]; then
    echo -e "${RED}错误: CANN 工具包路径无效: $ASCEND_HOME_PATH${NC}"
    exit 1
fi

echo "  ASCEND_HOME_PATH: $ASCEND_HOME_PATH"

# 检查编译器
if ! command -v cmake &> /dev/null; then
    echo -e "${RED}错误: 未找到 cmake 命令${NC}"
    exit 1
fi

CMAKE_VERSION=$(cmake --version | head -n1 | cut -d' ' -f3)
echo "  CMake 版本: $CMAKE_VERSION"

# 检查 CANN 编译器
if [ ! -f "$ASCEND_HOME_PATH/compiler/ccec_compiler" ]; then
    echo -e "${YELLOW}警告: 未找到 CANN 编译器${NC}"
fi

echo -e "${GREEN}✓ 编译环境检查完成${NC}"
echo ""

# 2. 清理构建目录（可选）
echo "[2/5] 准备构建目录..."
if [ "$CLEAN_BUILD" = true ]; then
    echo "  清理构建目录: $BUILD_DIR"
    rm -rf "$BUILD_DIR"
fi

mkdir -p "$BUILD_DIR"
echo -e "${GREEN}✓ 构建目录准备完成${NC}"
echo ""

# 3. 配置 CMake
echo "[3/5] 配置 CMake..."
cd "$BUILD_DIR"

CMAKE_ARGS=(
    -DCMAKE_BUILD_TYPE=$([ "$DEBUG_BUILD" = true ] && echo "Debug" || echo "Release")
    -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR"
    -DASCEND_HOME_PATH="$ASCEND_HOME_PATH"
    ..
)

cmake "${CMAKE_ARGS[@]}"
if [ $? -ne 0 ]; then
    echo -e "${RED}错误: CMake 配置失败${NC}"
    exit 1
fi

echo -e "${GREEN}✓ CMake 配置完成${NC}"
cd ..
echo ""

# 4. 编译算子
echo "[4/5] 编译算子..."
cd "$BUILD_DIR"

# 获取 CPU 核心数用于并行编译
CORE_NUM=$(nproc 2>/dev/null || echo 4)
echo "  使用 $CORE_NUM 个核心并行编译"

make -j$CORE_NUM
if [ $? -ne 0 ]; then
    echo -e "${RED}错误: 编译失败${NC}"
    exit 1
fi

echo -e "${GREEN}✓ 编译完成${NC}"
cd ..
echo ""

# 5. 安装算子
echo "[5/5] 安装算子..."
cd "$BUILD_DIR"

make install
if [ $? -ne 0 ]; then
    echo -e "${RED}错误: 安装失败${NC}"
    exit 1
fi

echo -e "${GREEN}✓ 安装完成${NC}"
cd ..
echo ""

# 构建完成
echo "========================================"
echo -e "${GREEN}构建完成！${NC}"
echo ""
echo "编译产物:"
echo "  Host 侧: $BUILD_DIR/op_host/"
echo "  Kernel 侧: $BUILD_DIR/op_kernel/"
echo ""
echo "安装位置: $INSTALL_DIR"
echo ""
echo "下一步:"
echo "  运行验证脚本: ./scripts/run_verification.sh"
echo "========================================"

exit 0