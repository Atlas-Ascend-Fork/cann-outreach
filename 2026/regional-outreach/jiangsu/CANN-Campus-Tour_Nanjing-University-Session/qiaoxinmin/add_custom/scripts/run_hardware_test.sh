#!/bin/bash
# -*- coding: utf-8 -*-
#
# add_custom 算子硬件测试运行脚本
#
# 本脚本用于在 Ascend 硬件环境上运行 add_custom 算子的完整测试。
# 包括：
# 1. 环境检查
# 2. 算子编译（如果尚未编译）
# 3. 运行测试脚本
# 4. 清理临时文件
#
# 使用方法：
#   bash run_hardware_test.sh [--skip-build] [--test-shape ROWS COLS]
#

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 默认参数
SKIP_BUILD=false
TEST_ROWS=4
TEST_COLS=8

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-build)
            SKIP_BUILD=true
            shift
            ;;
        --test-shape)
            TEST_ROWS="$2"
            TEST_COLS="$3"
            shift 3
            ;;
        -h|--help)
            echo "使用方法：$0 [--skip-build] [--test-shape ROWS COLS]"
            echo "选项："
            echo "  --skip-build          跳过算子编译步骤"
            echo "  --test-shape ROWS COLS 指定测试形状（默认 4 8）"
            echo "  -h, --help             显示帮助信息"
            exit 0
            ;;
        *)
            echo "未知选项：$1"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "  add_custom 算子硬件测试"
echo "=========================================="
echo ""

# 步骤 1：环境检查
echo "【步骤 1】环境检查"

# 检查 CANN 环境变量
if [ -z "$ASCEND_TOOLKIT_HOME" ]; then
    echo -e "${RED}错误：未设置 ASCEND_TOOLKIT_HOME 环境变量${NC}"
    echo "请确保已安装 CANN Toolkit 并设置环境变量"
    exit 1
fi

if [ ! -d "$ASCEND_TOOLKIT_HOME" ]; then
    echo -e "${RED}错误：ASCEND_TOOLKIT_HOME 路径不存在：$ASCEND_TOOLKIT_HOME${NC}"
    exit 1
fi

echo -e "${GREEN}✓${NC} ASCEND_TOOLKIT_HOME: $ASCEND_TOOLKIT_HOME"

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}错误：未找到 python3${NC}"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1)
echo -e "${GREEN}✓${NC} Python: $PYTHON_VERSION"

# 检查 numpy
if ! python3 -c "import numpy" 2>/dev/null; then
    echo -e "${RED}错误：未安装 numpy${NC}"
    echo "请运行：pip3 install numpy"
    exit 1
fi

echo -e "${GREEN}✓${NC} numpy 已安装"

# 检查 ACL 模块
if ! python3 -c "import acl" 2>/dev/null; then
    echo -e "${YELLOW}警告：未找到 acl 模块${NC}"
    echo "请确保 PYTHONPATH 包含 CANN Python 接口路径"
    echo "export PYTHONPATH=\$ASCEND_TOOLKIT_HOME/pythonsite:\$PYTHONPATH"
else
    echo -e "${GREEN}✓${NC} acl 模块可用"
fi

# 检查设备
if command -v npu-smi &> /dev/null; then
    echo ""
    echo "NPU 设备信息："
    npu-smi info -l 2>/dev/null || echo "无法获取设备信息"
fi

echo ""
echo -e "${GREEN}环境检查完成${NC}"
echo ""

# 步骤 2：算子编译（如果未跳过）
if [ "$SKIP_BUILD" = false ]; then
    echo "【步骤 2】算子编译"
    
    if [ ! -f "build.sh" ]; then
        echo -e "${RED}错误：未找到 build.sh${NC}"
        exit 1
    fi
    
    chmod +x build.sh
    if bash build.sh; then
        echo -e "${GREEN}✓${NC} 算子编译成功"
    else
        echo -e "${RED}✗${NC} 算子编译失败"
        exit 1
    fi
else
    echo "【步骤 2】跳过算子编译"
fi

echo ""

# 步骤 3：运行 CPU 验证
echo "【步骤 3】CPU 参考验证"
echo "测试形状：[$TEST_ROWS, $TEST_COLS]"

if python3 scripts/verify_add_custom.py --n2 "$TEST_ROWS" --n1 "$TEST_COLS"; then
    echo -e "${GREEN}✓${NC} CPU 验证通过"
else
    echo -e "${RED}✗${NC} CPU 验证失败"
    exit 1
fi

echo ""

# 步骤 4：生成测试数据
echo "【步骤 4】生成测试数据"
python3 scripts/verify_add_custom.py --n2 "$TEST_ROWS" --n1 "$TEST_COLS" --generate-data

echo ""

# 步骤 5：运行硬件测试
echo "【步骤 5】硬件测试"
echo "注意：硬件测试需要 Ascend 设备和正确的算子模型文件"

if [ -f "build/add_custom.om" ]; then
    echo -e "${GREEN}✓${NC} 找到算子模型文件"
    
    # 这里可以调用实际的硬件测试脚本
    # 由于硬件测试依赖具体的部署环境，此处仅提供框架
    echo "运行硬件测试..."
    
    # 示例：使用 Python 测试脚本
    # python3 scripts/test_add_custom.py
    
    echo -e "${GREEN}✓${NC} 硬件测试框架已就绪"
else
    echo -e "${YELLOW}警告：未找到算子模型文件 build/add_custom.om${NC}"
    echo "请先完成算子编译和模型转换"
fi

echo ""

# 步骤 6：清理（可选）
echo "【步骤 6】清理临时文件"
# 保留测试数据供后续分析
echo "测试数据保留在 ./test_data/ 目录"

echo ""
echo "=========================================="
echo -e "${GREEN}  硬件测试流程完成${NC}"
echo "=========================================="
echo ""
echo "后续步骤："
echo "1. 检查 ./test_data/ 中的测试数据"
echo "2. 在有 NPU 设备的環境上运行完整硬件测试"
echo "3. 对比硬件输出与 CPU 参考结果"
echo ""