#!/bin/bash
# add_custom 测试脚本：生成数据 -> (执行算子，见 README) -> 精度校验
# 用法: bash run_test.sh [算子输出 output_z.bin 的路径]
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
DATA_DIR="$SCRIPT_DIR/data"

# 1. 生成输入数据与期望结果
python3 "$SCRIPT_DIR/gen_data.py" 8,2048 "$DATA_DIR"

# 2. 执行算子得到 output_z.bin
#    在 CANN 环境中通过 msopst / acl 单算子用例 / 框架加载算子后执行，
#    将算子输出保存为 output_z.bin 后放到 DATA_DIR 下，例如：
#      cp /path/to/output_z.bin "$DATA_DIR/output_z.bin"
OUTPUT_Z="$1"
if [ -z "$OUTPUT_Z" ]; then
    OUTPUT_Z="$DATA_DIR/output_z.bin"
fi

# 3. 精度校验
python3 "$SCRIPT_DIR/verify_result.py" "$OUTPUT_Z" "$DATA_DIR/golden_z.bin"
