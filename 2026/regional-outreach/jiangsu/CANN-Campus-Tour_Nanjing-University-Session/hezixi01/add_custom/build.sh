#!/bin/bash
# ============================================================
# add_custom 算子构建入口
# 用法: bash build.sh
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OP_ROOT="$(cd "$SCRIPT_DIR" && pwd)"

echo "============================================"
echo "add_custom 算子构建"
echo "工程根目录: $OP_ROOT"
echo "============================================"

# 检查 Ascend C 环境变量
if [ -z "$ASCEND_TOOLKIT_HOME" ]; then
    echo "[WARN] ASCEND_TOOLKIT_HOME 未设置, 请检查 Ascend C 环境。"
fi

# 创建构建目录
BUILD_DIR="$OP_ROOT/build"
mkdir -p "$BUILD_DIR"

# 进入构建目录
cd "$BUILD_DIR"

# 执行 CMake 配置
echo "[INFO] 执行 CMake 配置..."
cmake "$OP_ROOT"

# 执行编译
echo "[INFO] 执行编译..."
make -j$(nproc)

echo "============================================"
echo "[SUCCESS] add_custom 算子构建完成!"
echo "构建产物目录: $BUILD_DIR"
echo "============================================"