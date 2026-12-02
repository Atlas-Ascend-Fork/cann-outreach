#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 InplaceRsqrt 算子的输入数据与期望结果（golden）数据。

用法:
    python3 gen_data.py [--shape 64,32,16,16] [--outdir ./data]

生成:
    <outdir>/input.bin    输入张量 (float16, little-endian)
    <outdir>/golden.bin   期望输出 1/sqrt(x) (float16)
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="InplaceRsqrt data generator")
    parser.add_argument("--shape", type=str, default="64,32,16,16",
                        help="4 维形状 N4,N3,N2,N1，默认 64,32,16,16")
    parser.add_argument("--outdir", type=str, default="./data",
                        help="输出目录，默认 ./data")
    args = parser.parse_args()

    shape = tuple(int(d) for d in args.shape.split(","))
    if len(shape) != 4:
        raise ValueError("shape 必须是 4 维: N4,N3,N2,N1")
    if any(d <= 0 for d in shape):
        raise ValueError("shape 每一维都必须大于 0")

    total = int(np.prod(shape))
    # 在 (0, 4] 区间内生成正数，保证 sqrt 有定义
    x = (np.random.rand(total).astype(np.float32) * 3.0 + 1.0)

    golden = (1.0 / np.sqrt(x.astype(np.float32)))

    os.makedirs(args.outdir, exist_ok=True)
    in_path = os.path.join(args.outdir, "input.bin")
    gd_path = os.path.join(args.outdir, "golden.bin")
    x.astype(np.float16).tofile(in_path)
    golden.astype(np.float16).tofile(gd_path)

    print("shape: %s, total elements: %d" % (list(shape), total))
    print("input  -> %s" % in_path)
    print("golden -> %s" % gd_path)


if __name__ == "__main__":
    main()
