#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的测试输入数据 x.bin / y.bin 与参考结果 golden.bin。

用法:
    python3 gen_data.py [--n2 4] [--n1 8] [--out .]
"""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="generate add_custom test data")
    parser.add_argument("--n2", type=int, default=4, help="shape dim0")
    parser.add_argument("--n1", type=int, default=8, help="shape dim1")
    parser.add_argument("--out", type=str, default=".", help="output dir")
    args = parser.parse_args()

    x = (np.random.rand(args.n2, args.n1) * 2 - 1).astype(np.float16)
    y = (np.random.rand(args.n2, args.n1) * 2 - 1).astype(np.float16)
    golden = (x + y).astype(np.float16)

    np.save("x.bin", x) if args.out == "." else np.save(f"{args.out}/x.bin", x)
    np.save("y.bin", y) if args.out == "." else np.save(f"{args.out}/y.bin", y)
    np.save("golden.bin", golden) if args.out == "." else np.save(f"{args.out}/golden.bin", golden)

    print(f"shape=[{args.n2},{args.n1}] dtype=float16")
    print("x.bin, y.bin, golden.bin generated" + ("" if args.out == "." else f" in {args.out}"))


if __name__ == "__main__":
    main()
