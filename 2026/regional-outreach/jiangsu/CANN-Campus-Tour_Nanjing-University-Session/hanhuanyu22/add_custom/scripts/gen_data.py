#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 测试数据生成脚本
生成 x.bin / y.bin（float16），shape 默认 [8, 8192]，供执行算子时使用。
用法: python3 gen_data.py [--n2 8] [--n1 8192] [--out ./output/result]
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="generate add_custom test data")
    parser.add_argument("--n2", type=int, default=8, help="dim 0 of shape [N2, N1]")
    parser.add_argument("--n1", type=int, default=8192, help="dim 1 of shape [N2, N1]")
    parser.add_argument("--out", default="./output/result", help="output directory")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    size = args.n2 * args.n1

    x = np.random.uniform(-10.0, 10.0, size).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, size).astype(np.float16)

    x.tofile(os.path.join(args.out, "x.bin"))
    y.tofile(os.path.join(args.out, "y.bin"))
    print(f"generated x.bin, y.bin: shape=[{args.n2}, {args.n1}], dtype=float16, out={args.out}")


if __name__ == "__main__":
    main()
