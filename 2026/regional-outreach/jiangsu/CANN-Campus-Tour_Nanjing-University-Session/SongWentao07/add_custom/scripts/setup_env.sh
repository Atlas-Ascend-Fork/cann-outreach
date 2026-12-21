#!/bin/bash
# -*- coding: utf-8 -*-
"""
add_custom 算子环境配置脚本

该脚本用于配置 CANN 开发环境：
1. 检查 CANN 工具包安装
2. 设置环境变量
3. 检查 Python 依赖
4. 验证 NPU 设备可用性

使用方法:
    source scripts/setup_env.sh
"""

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo "========================================"
echo "add_custom 算子环境配置"
echo "========================================"
echo ""

# 1. 检查 CANN 工具包
echo "[1/4] 检查 CANN 工具包..."
if [ -z "$ASCEND_HOME_PATH" ]; then
    # 尝试默认安装路径
    for path in /usr/local/Ascend/ascend-toolkit/latest \
                /opt/huawei/Ascend/ascend-toolkit/latest \
                $HOME/Ascend/ascend-toolkit/latest; do
        if [ -d "$path" ]; then
            export ASCEND_HOME_PATH="$path"
            break
        fi
    done
fi

if [ -z "$ASCEND_HOME_PATH" ]; then
    echo -e "${RED}错误: 未找到 CANN 工具包${NC}"
    echo "请设置 ASCEND_HOME_PATH 环境变量"
    return 1
fi

echo "  ASCEND_HOME_PATH: $ASCEND_HOME_PATH"
echo -e "${GREEN}✓ CANN 工具包检查通过${NC}"
echo ""

# 2. 设置环境变量
echo "[2/4] 设置环境变量..."
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH"
export PYTHONPATH="$ASCEND_HOME_PATH/python/site-packages:$PYTHONPATH"
export PATH="$ASCEND_HOME_PATH/bin:$PATH"

echo "  LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "  PYTHONPATH: $PYTHONPATH"
echo "  PATH: $PATH"
echo -e "${GREEN}✓ 环境变量设置完成${NC}"
echo ""

# 3. 检查 Python 依赖
echo "[3/4] 检查 Python 依赖..."
PYTHON_DEPS=("numpy" "acl" "npu_bridge")
MISSING_DEPS=()

for dep in "${PYTHON_DEPS[@]}"; do
    if python3 -c "import $dep" 2>/dev/null; then
        echo -e "  ${GREEN}✓${NC} $dep"
    else
        echo -e "  ${RED}✗${NC} $dep (缺失)"
        MISSING_DEPS+=("$dep")
    fi
done

if [ ${#MISSING_DEPS[@] -gt 0} ]; then
    echo ""
    echo -e "${YELLOW}警告: 以下 Python 依赖缺失:${NC}"
    echo "  ${MISSING_DEPS[*]}"
    echo "请运行: pip3 install ${MISSING_DEPS[*]}"
fi
echo ""

# 4. 验证 NPU 设备
echo "[4/4] 验证 NPU 设备..."
if command -v npu-smi &> /dev/null; then
    NPU_COUNT=$(npu-smi info -l | grep -c "NPU" || echo "0")
    if [ "$NPU_COUNT" -gt 0 ]; then
        echo -e "${GREEN}✓ 检测到 $NPU_COUNT 个 NPU 设备${NC}"
        npu-smi info
    else
        echo -e "${YELLOW}警告: 未检测到 NPU 设备${NC}"
    fi
else
    echo -e "${YELLOW}警告: npu-smi 命令不可用，无法验证 NPU 设备${NC}"
fi
echo ""

# 配置完成
echo "========================================"
echo -e "${GREEN}环境配置完成！${NC}"
echo ""
echo "使用以下命令验证配置:"
echo "  source scripts/setup_env.sh"
echo ""
echo "然后可以运行:"
echo "  ./build.sh              # 编译算子"
echo "  ./scripts/run_verification.sh  # 验证算子"
echo "========================================"

return 0