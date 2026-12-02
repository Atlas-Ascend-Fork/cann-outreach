#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 算子测试数据生成脚本

生成 4 维 [N4, N3, N2, N1] float16 输入数据 x 与期望输出 golden：
    x.bin        输入数据（二进制，float16 小端）
    golden.bin   期望输出 max(0, x)

用法：
    python3 gen_data.py [--shape 8 4 64 64] [--out_dir ./data] [--seed 42]
"""

import argparse
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Relu 算子测试数据生成")
    parser.add_argument("--shape", type=int, nargs=4,
                        default=[8, 4, 64, 64],
                        help="4 维输入 Shape [N4, N3, N2, N1]，默认 8 4 64 64")
    parser.add_argument("--out_dir", type=str, default="./data",
                        help="数据输出目录，默认 ./data")
    parser.add_argument("--seed", type=int, default=42, help="随机数种子")
    return parser.parse_args()


def main():
    args = parse_args()
    shape = tuple(args.shape)
    os.makedirs(args.out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    # 正负混合数据，覆盖 relu 的两个分支
    x = rng.standard_normal(shape).astype(np.float16)
    golden = np.maximum(x, np.float16(0)).astype(np.float16)

    x_path = os.path.join(args.out_dir, "x.bin")
    golden_path = os.path.join(args.out_dir, "golden.bin")
    x.tofile(x_path)
    golden.tofile(golden_path)

    print("Shape [N4, N3, N2, N1] = {}".format(list(shape)))
    print("元素总数: {}".format(x.size))
    print("生成输入: {}".format(x_path))
    print("生成期望输出: {}".format(golden_path))


if __name__ == "__main__":
    main()
