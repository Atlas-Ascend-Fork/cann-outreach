#!/bin/bash
# 一键验证 InplaceRsqrt 算子：生成数据 -> 运行算子 -> 校验结果
# 需先在昇腾环境完成编译（见 build.sh / README.md）
set -e

N4=${1:-2}
N3=${2:-4}
N2=${3:-8}
N1=${4:-128}

python3 scripts/gen_data.py "$N4" "$N3" "$N2" "$N1"
./build/inplace_rsqrt input.bin output.bin "$N4" "$N3" "$N2" "$N1"
python3 scripts/verify.py
