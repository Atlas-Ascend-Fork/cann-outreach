#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的测试输入数据与 golden 数据。

用法:
    python3 gen_data.py [N2 N1]

输出（默认写入 build_out/data 目录，可用 --out 指定）:
    input_0.bin : x 张量数据 (float16)
    input_1.bin : y 张量数据 (float16)
    golden.bin  : 期望输出 z = x + y (float16)
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="add_custom test data generator")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "build_out", "data"),
                        help="输出目录，默认 build_out/data")
    parser.add_argument("--shape", nargs=2, type=int, default=[4, 256],
                        metavar=("N2", "N1"), help="2 维 shape，如 --shape 4 256")
    args = parser.parse_args()

    n2, n1 = args.shape
    if n2 <= 0 or n1 <= 0:
        raise ValueError("shape 各维必须为正整数")

    x = np.random.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    z = x + y  # numpy 的 float16 加法即为 golden 结果

    os.makedirs(args.out, exist_ok=True)
    x.tofile(os.path.join(args.out, "input_0.bin"))
    y.tofile(os.path.join(args.out, "input_1.bin"))
    z.tofile(os.path.join(args.out, "golden.bin"))

    print("shape: [%d, %d], dtype: float16" % (n2, n1))
    print("generated files in %s: input_0.bin input_1.bin golden.bin" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
