#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子测试数据生成脚本。

在 data_dir 下生成：
    x.bin       输入张量 x（float16, 二进制）
    y.bin       输入张量 y（float16, 二进制）
    golden.bin  金标结果 z = x + y（float16, 二进制）

用法:
    python3 gen_data.py [--shape 8 128] [--out-dir ./data]
"""
import argparse
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom test data generator")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 128],
                        help="二维 shape [N2, N1]，默认 8 128")
    parser.add_argument("--out-dir", type=str, default="./data",
                        help="数据输出目录，默认 ./data")
    return parser.parse_args()


def main():
    args = parse_args()
    shape = (args.shape[0], args.shape[1])
    os.makedirs(args.out_dir, exist_ok=True)

    np.random.seed(42)
    x = np.random.uniform(-10.0, 10.0, size=shape).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, size=shape).astype(np.float16)
    golden = (x + y).astype(np.float16)

    x.tofile(os.path.join(args.out_dir, "x.bin"))
    y.tofile(os.path.join(args.out_dir, "y.bin"))
    golden.tofile(os.path.join(args.out_dir, "golden.bin"))

    print("[INFO] shape           = {}".format(list(shape)))
    print("[INFO] total elements  = {}".format(x.size))
    print("[INFO] data written to: {}".format(os.path.abspath(args.out_dir)))


if __name__ == "__main__":
    main()
