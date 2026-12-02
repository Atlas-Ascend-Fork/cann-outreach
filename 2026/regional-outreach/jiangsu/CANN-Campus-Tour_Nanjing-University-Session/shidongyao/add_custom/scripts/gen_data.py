#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子验证所需的输入数据文件 x.bin / y.bin（float16, ND）。"""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="gen input data for add_custom")
    parser.add_argument("--shape", type=str, default="8,2048", help="2 维形状，如 8,2048")
    parser.add_argument("--dir", type=str, default="./input", help="数据输出目录")
    args = parser.parse_args()

    shape = [int(dim) for dim in args.shape.split(",")]
    assert len(shape) == 2, "add_custom 仅支持 2 维 shape [N2, N1]"

    np.random.seed(42)
    x = np.random.randn(*shape).astype(np.float16)
    y = np.random.randn(*shape).astype(np.float16)

    import os
    os.makedirs(args.dir, exist_ok=True)
    x.tofile(os.path.join(args.dir, "x.bin"))
    y.tofile(os.path.join(args.dir, "y.bin"))
    print("已生成数据:")
    print("  {}/x.bin  shape={} dtype=float16".format(args.dir, shape))
    print("  {}/y.bin  shape={} dtype=float16".format(args.dir, shape))


if __name__ == "__main__":
    main()
