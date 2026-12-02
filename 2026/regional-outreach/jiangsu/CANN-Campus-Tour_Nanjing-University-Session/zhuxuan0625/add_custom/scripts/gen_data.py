#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子输入数据生成脚本
生成 float16 的输入 x、y，以及 numpy 计算的参考结果 golden（z = x + y）。
用法:
    python3 gen_data.py --shape 8 16 --dir ./data
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="add_custom data generator")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 16],
                        metavar=("N2", "N1"), help="2 维张量形状 [N2, N1]")
    parser.add_argument("--dir", type=str, default="./data",
                        help="数据输出目录")
    args = parser.parse_args()

    n2, n1 = args.shape[0], args.shape[1]
    total = n2 * n1

    x = np.random.uniform(-10, 10, size=(n2, n1)).astype(np.float16)
    y = np.random.uniform(-10, 10, size=(n2, n1)).astype(np.float16)
    golden = (x + y).astype(np.float16)

    os.makedirs(args.dir, exist_ok=True)
    x.tofile(os.path.join(args.dir, "x.bin"))
    y.tofile(os.path.join(args.dir, "y.bin"))
    golden.tofile(os.path.join(args.dir, "golden.bin"))

    print("shape: [{}, {}], total: {}".format(n2, n1, total))
    print("已生成: x.bin, y.bin, golden.bin -> {}".format(os.path.abspath(args.dir)))


if __name__ == "__main__":
    main()
