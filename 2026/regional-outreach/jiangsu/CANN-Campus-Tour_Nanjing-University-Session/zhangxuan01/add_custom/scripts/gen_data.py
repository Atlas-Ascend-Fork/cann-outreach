#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子测试数据生成脚本。

生成 float16、ND 格式的二进制输入与 golden 结果，供 aclnn 单算子调用程序
（scripts/aclnn_add_custom.cpp）与结果比对脚本（scripts/verify_result.py）使用：

    input_x.bin   输入 x，形状 [N2, N1]，float16，行主序
    input_y.bin   输入 y，形状 [N2, N1]，float16，行主序
    golden_z.bin  期望结果 z = x + y，float16，行主序

用法：
    python3 scripts/gen_data.py                                  # 默认 [8, 2048]
    python3 scripts/gen_data.py --shape 16 1024 --out-dir ./build/test
"""

import argparse
import os
import sys

import numpy as np

from golden import add_golden

# 随机取值范围：控制在 [-1, 1]，保证 float16 加法既不溢出也不丢失有效位
VALUE_MIN = -1.0
VALUE_MAX = 1.0


def parse_args():
    parser = argparse.ArgumentParser(description="生成 add_custom 算子的输入数据与 golden 数据")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 2048],
                        metavar=("N2", "N1"), help="输入张量形状 [N2, N1]，默认 [8, 2048]")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子，默认 2026")
    parser.add_argument("--out-dir", type=str, default="./data",
                        help="数据输出目录，默认 ./data")
    return parser.parse_args()


def main():
    args = parse_args()
    n2, n1 = args.shape
    if n2 <= 0 or n1 <= 0:
        print("[ERROR] shape 的各维必须为正整数，当前为 [%d, %d]" % (n2, n1), file=sys.stderr)
        return 1

    rng = np.random.default_rng(args.seed)
    x = rng.uniform(VALUE_MIN, VALUE_MAX, size=(n2, n1)).astype(np.float16)
    y = rng.uniform(VALUE_MIN, VALUE_MAX, size=(n2, n1)).astype(np.float16)
    z = add_golden(x, y)

    os.makedirs(args.out_dir, exist_ok=True)
    x.tofile(os.path.join(args.out_dir, "input_x.bin"))
    y.tofile(os.path.join(args.out_dir, "input_y.bin"))
    z.tofile(os.path.join(args.out_dir, "golden_z.bin"))

    print("shape        : [%d, %d]" % (n2, n1))
    print("dtype        : float16")
    print("element count: %d" % (n2 * n1))
    print("output dir   : %s" % os.path.abspath(args.out_dir))
    print("files        : input_x.bin / input_y.bin / golden_z.bin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
