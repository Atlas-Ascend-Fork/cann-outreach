#!/bin/bash
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本

该脚本用于自动化验证 add_custom 算子的正确性和性能：
1. 检查编译产物
2. 执行功能测试
3. 执行性能测试（可选）
4. 生成验证报告

使用方法:
    ./run_verification.sh [--build-dir <path>] [--device <npu_id>] [--quick]
"""

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 默认参数
BUILD_DIR="./build"
DEVICE_ID=0
QUICK_MODE=false
TEST_SHAPES="32x64 64x128 128x256"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --device)
            DEVICE_ID="$2"
            shift 2
            ;;
        --quick)
            QUICK_MODE=true
            shift
            ;;
        -h|--help)
            echo "用法: $0 [--build-dir <path>] [--device <npu_id>] [--quick]"
            echo ""
            echo "选项:"
            echo "  --build-dir    构建目录路径 (默认: ./build)"
            echo "  --device        NPU 设备 ID (默认: 0)"
            echo "  --quick         快速模式，仅运行基本功能测试"
            echo "  -h, --help      显示帮助信息"
            exit 0
            ;;
        *)
            echo "错误: 未知参数 '$1'"
            exit 1
            ;;
    esac
done

# 打印配置信息
echo "========================================"
echo "add_custom 算子验证"
echo "========================================"
echo "构建目录: $BUILD_DIR"
echo "设备 ID: $DEVICE_ID"
echo "快速模式: $QUICK_MODE"
echo ""

# 检查构建产物
echo "[1/4] 检查构建产物..."
if [ ! -d "$BUILD_DIR" ]; then
    echo -e "${RED}错误: 构建目录 '$BUILD_DIR' 不存在${NC}"
    echo "请先运行 ./build.sh 编译算子"
    exit 1
fi

if [ ! -f "$BUILD_DIR/op_host/add_custom.so" ]; then
    echo -e "${RED}警告: 未找到 Host 侧编译产物${NC}"
fi

echo -e "${GREEN}✓ 构建产物检查完成${NC}"
echo ""

# 执行功能测试
echo "[2/4] 执行功能测试..."
TEST_COUNT=0
PASS_COUNT=0

for shape in $TEST_SHAPES; do
    IFS='x' read -r N2 N1 <<< "$shape"
    echo "  测试 Shape: [$N2, $N1]"
    
    if python3 scripts/test_add_custom.py \
        --device $DEVICE_ID \
        --shape $N2 $N1 \
        --dtype float16; then
        ((PASS_COUNT++))
    else
        echo -e "${RED}  测试失败: [$N2, $N1]${NC}"
    fi
    ((TEST_COUNT++))
    
    # 快速模式下仅测试第一个 Shape
    if [ "$QUICK_MODE" = true ]; then
        break
    fi
done

echo ""
echo "功能测试结果: $PASS_COUNT/$TEST_COUNT 通过"
echo ""

# 性能测试（可选）
if [ "$QUICK_MODE" = false ]; then
    echo "[3/4] 执行性能测试..."
    
    # 检查是否有性能测试脚本
    if [ -f "scripts/benchmark_add_custom.py" ]; then
        python3 scripts/benchmark_add_custom.py \
            --device $DEVICE_ID \
            --shape 128 256 \
            --dtype float16
        echo -e "${GREEN}✓ 性能测试完成${NC}"
    else
        echo -e "${YELLOW}跳过: 未找到性能测试脚本${NC}"
    fi
else
    echo "[3/4] 性能测试（快速模式下跳过）"
fi

echo ""

# 生成验证报告
echo "[4/4] 生成验证报告..."
REPORT_FILE="verification_report_$(date +%Y%m%d_%H%M%S).txt"

cat > "$REPORT_FILE" << EOF
add_custom 算子验证报告
========================
生成时间: $(date '+%Y-%m-%d %H:%M:%S')
构建目录: $BUILD_DIR
设备 ID: $DEVICE_ID
快速模式: $QUICK_MODE

功能测试:
  总测试数: $TEST_COUNT
  通过数: $PASS_COUNT
  失败数: $((TEST_COUNT - PASS_COUNT))

测试 Shape:
$TEST_SHAPES

EOF

if [ "$PASS_COUNT" -eq "$TEST_COUNT" ]; then
    echo -e "${GREEN}验证状态: 通过${NC}" | tee -a "$REPORT_FILE"
    EXIT_CODE=0
else
    echo -e "${RED}验证状态: 失败${NC}" | tee -a "$REPORT_FILE"
    EXIT_CODE=1
fi

echo "报告已保存到: $REPORT_FILE"
echo ""
echo "========================================"
if [ $EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}验证完成！${NC}"
else
    echo -e "${RED}验证失败，请检查日志${NC}"
fi
echo "========================================"

exit $EXIT_CODE