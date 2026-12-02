#!/usr/bin/env python3
"""生成 add_custom 算子的输入数据与期望输出（golden）。

用法:
    python3 gen_data.py --shape 4,16 --out ./data

生成文件:
    x.bin       输入张量 x (float16)
    y.bin       输入张量 y (float16)
    golden.bin  期望输出 z = x + y (float16)
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="生成 add_custom 测试数据")
    parser.add_argument("--shape", default="4,16", help="张量形状，逗号分隔，如 4,16")
    parser.add_argument("--out", default="./data", help="数据输出目录")
    args = parser.parse_args()

    shape = tuple(int(d) for d in args.shape.split(","))
    os.makedirs(args.out, exist_ok=True)

    np.random.seed(0)
    x = np.random.uniform(-100, 100, size=shape).astype(np.float16)
    y = np.random.uniform(-100, 100, size=shape).astype(np.float16)
    golden = (x + y).astype(np.float16)

    x.tofile(os.path.join(args.out, "x.bin"))
    y.tofile(os.path.join(args.out, "y.bin"))
    golden.tofile(os.path.join(args.out, "golden.bin"))

    print(f"[INFO] 已生成数据 shape={shape} -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
