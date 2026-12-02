#!/bin/bash
# add_custom 验证脚本：生成输入数据 -> 提示如何执行算子 -> 校验输出
# 用法: ./scripts/run_verify.sh
set -e

cd "$(dirname "$0")"

echo "[1/3] 生成输入数据 x.bin / y.bin ..."
python3 gen_data.py 8 128

echo "[2/3] 请在 CANN 环境下编译并执行算子生成 z.bin（参见 README.md 验证方法）"

echo "[3/3] 校验输出结果 ..."
python3 verify_result.py z.bin
