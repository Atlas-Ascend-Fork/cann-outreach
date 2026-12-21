#!/bin/bash
# -*- coding: utf-8 -*-
#
# add_custom 算子构建脚本
#
# 本脚本是 add_custom 算子的构建入口，负责：
# 1. 环境检查（CANN Toolkit、编译器）
# 2. 创建构建目录
# 3. 运行 CMake 配置
# 4. 编译 Host 侧和 Kernel 侧代码
# 5. 打包输出产物
#
# 使用方法：
#   bash build.sh [--debug] [--clean] [--verbose]
#

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 默认参数
BUILD_TYPE="Release"
CLEAN_BUILD=false
VERBOSE=false
BUILD_DIR="./build"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        --clean)
            CLEAN_BUILD=true
            shift
            ;;
        --verbose)
            VERBOSE=true
            shift
            ;;
        -h|--help)
            echo "使用方法：$0 [--debug] [--clean] [--verbose]"
            echo "选项："
            echo "  --debug      构建 Debug 版本（默认 Release）"
            echo "  --clean      清理后重新构建"
            echo "  --verbose     显示详细编译信息"
            echo "  -h, --help   显示帮助信息"
            exit 0
            ;;
        *)
            echo "未知选项：$1"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "  add_custom 算子构建"
echo "=========================================="
echo ""

# 步骤 1：环境检查
echo "【步骤 1】环境检查"

# 检查 CANN 环境变量
if [ -z "$ASCEND_TOOLKIT_HOME" ]; then
    echo -e "${RED}错误：未设置 ASCEND_TOOLKIT_HOME 环境变量${NC}"
    echo ""
    echo "请确保已安装 CANN Toolkit 并设置环境变量："
    echo "  export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest"
    echo "  export PATH=\$ASCEND_TOOLKIT_HOME/bin:\$PATH"
    echo "  export LD_LIBRARY_PATH=\$ASCEND_TOOLKIT_HOME/lib64:\$LD_LIBRARY_PATH"
    echo ""
    echo "或者在 ~/.bashrc 中添加上述配置后运行：source ~/.bashrc"
    exit 1
fi

if [ ! -d "$ASCEND_TOOLKIT_HOME" ]; then
    echo -e "${RED}错误：ASCEND_TOOLKIT_HOME 路径不存在：$ASCEND_TOOLKIT_HOME${NC}"
    exit 1
fi

echo -e "${GREEN}✓${NC} ASCEND_TOOLKIT_HOME: $ASCEND_TOOLKIT_HOME"

# 检查编译器
if ! command -v ccec &> /dev/null; then
    echo -e "${YELLOW}警告：未找到 ccec 编译器（Ascend C 编译器）${NC}"
    echo "Kernel 侧编译可能失败"
    echo "请确保 CANN Toolkit 已正确安装"
else
    CCEC_VERSION=$(ccec --version 2>&1 | head -n1 || echo "unknown")
    echo -e "${GREEN}✓${NC} ccec 编译器：$CCEC_VERSION"
fi

# 检查 CMake
if ! command -v cmake &> /dev/null; then
    echo -e "${RED}错误：未找到 cmake${NC}"
    echo "请安装 CMake 3.10 或更高版本"
    exit 1
fi

CMAKE_VERSION=$(cmake --version | head -n1 | cut -d' ' -f3)
echo -e "${GREEN}✓${NC} cmake: $CMAKE_VERSION"

# 检查 g++
if ! command -v g++ &> /dev/null; then
    echo -e "${RED}错误：未找到 g++ 编译器${NC}"
    echo "请安装 g++ 4.8.5 或更高版本"
    exit 1
fi

GXX_VERSION=$(g++ --version | head -n1 | cut -d' ' -f3)
echo -e "${GREEN}✓${NC} g++: $GXX_VERSION"

echo ""
echo -e "${GREEN}环境检查完成${NC}"
echo ""

# 步骤 2：清理（如果指定）
if [ "$CLEAN_BUILD" = true ]; then
    echo "【步骤 2】清理构建目录"
    if [ -d "$BUILD_DIR" ]; then
        rm -rf "$BUILD_DIR"
        echo -e "${GREEN}✓${NC} 已删除 $BUILD_DIR"
    else
        echo "构建目录不存在，跳过清理"
    fi
    echo ""
fi

# 步骤 3：创建构建目录
echo "【步骤 3】创建构建目录"
mkdir -p "$BUILD_DIR"
echo -e "${GREEN}✓${NC} 构建目录：$BUILD_DIR"
echo ""

# 步骤 4：CMake 配置
echo "【步骤 4】CMake 配置"
cd "$BUILD_DIR"

CMAKE_ARGS="-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
if [ "$VERBOSE" = true ]; then
    CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_VERBOSE_MAKEFILE=ON"
fi

if cmake .. $CMAKE_ARGS; then
    echo -e "${GREEN}✓${NC} CMake 配置成功"
else
    echo -e "${RED}✗${NC} CMake 配置失败"
    exit 1
fi

cd ..
echo ""

# 步骤 5：编译
echo "【步骤 5】编译算子"
echo "构建类型：$BUILD_TYPE"

if [ "$VERBOSE" = true ]; then
    make -C "$BUILD_DIR" VERBOSE=1
else
    make -C "$BUILD_DIR" -j$(nproc)
fi

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓${NC} 编译成功"
else
    echo -e "${RED}✗${NC} 编译失败"
    exit 1
fi

echo ""

# 步骤 6：显示输出产物
echo "【步骤 6】输出产物"
echo "构建目录：$BUILD_DIR"
echo ""
echo "产物列表："
if [ -d "$BUILD_DIR/lib" ]; then
    ls -lh "$BUILD_DIR/lib" 2>/dev/null || echo "  (空)"
fi
if [ -d "$BUILD_DIR/bin" ]; then
    ls -lh "$BUILD_DIR/bin" 2>/dev/null || echo "  (空)"
fi

echo ""
echo "=========================================="
echo -e "${GREEN}  构建完成${NC}"
echo "=========================================="
echo ""
echo "下一步："
echo "1. 运行测试：bash scripts/run_hardware_test.sh"
echo "2. 查看日志：cat $BUILD_DIR/build.log"
echo ""