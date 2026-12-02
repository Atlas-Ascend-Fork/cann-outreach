#!/bin/bash
# 生成标准 atanh 算子工程（msopgen）
# 用法: bash scripts/gen_project.sh [输出目录]
# 前置: 已 source CANN 环境 (set_env.sh)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OP_ROOT="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="${1:-$OP_ROOT/out}"

# 1. 检查环境
if ! command -v msopgen >/dev/null 2>&1; then
    echo "错误: 未找到 msopgen，请先 source CANN 环境变量:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

# 2. 用算子原型 json 生成标准工程框架
echo "==> 使用 msopgen 生成工程: $OUTPUT_DIR"
msopgen gen \
    -i "$SCRIPT_DIR/atanh.json" \
    -c ai_core-Ascend910 \
    -lan cpp \
    -out "$OUTPUT_DIR"

# 3. 拷入算子实现源码
echo "==> 拷入算子源码"
cp -f "$OP_ROOT/op_kernel/atanh_custom.cpp"   "$OUTPUT_DIR/cmake/util"        2>/dev/null || true
cp -f "$OP_ROOT/op_host/atanh_custom.cpp"     "$OUTPUT_DIR/op_host/"
cp -f "$OP_ROOT/op_host/atanh_custom_tiling.h" "$OUTPUT_DIR/op_host/"
# kernel 源码放入 kernel 目录（标准工程中为 kernels/ 或 op_kernel/，视 msopgen 版本而定）
KERNEL_DIR=""
for d in "$OUTPUT_DIR/kernel" "$OUTPUT_DIR/op_kernel" "$OUTPUT_DIR/kernels"; do
    [ -d "$d" ] && KERNEL_DIR="$d" && break
done
if [ -n "$KERNEL_DIR" ]; then
    cp -f "$OP_ROOT/op_kernel/atanh_custom.cpp" "$KERNEL_DIR/"
else
    echo "警告: 未找到 kernel 目录，请手动放置 op_kernel/atanh_custom.cpp"
fi

# 4. 编译验证
echo "==> 开始编译标准工程"
cd "$OUTPUT_DIR"
bash build.sh

echo "==> 完成。产物位于 $OUTPUT_DIR/build_out"
