#!/bin/bash
# 一键验证 add_custom 算子：生成数据 -> 运行算子 -> 校验结果
# 需先在昇腾环境完成编译（见 build.sh / README.md）
set -e

N2=${1:-64}
N1=${2:-128}

python3 scripts/gen_data.py "$N2" "$N1"
./build/add_custom input_x.bin input_y.bin output_z.bin "$N2" "$N1"
python3 scripts/verify.py
