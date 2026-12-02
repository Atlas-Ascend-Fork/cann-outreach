#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 atanh 算子的输入数据文件（float16 二进制，按一维展开）。"""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="generate atanh input data")
    parser.add_argument("--length", type=int, default=4096, help="元素总数，如 N4*N3*N2*N1")
    parser.add_argument("--low", type=float, default=-0.99, help="随机数下界（定义域 |x|<1）")
    parser.add_argument("--high", type=float, default=0.99, help="随机数上界")
    parser.add_argument("--output", default="input.bin", help="输出文件名")
    args = parser.parse_args()

    data = np.random.uniform(args.low, args.high, args.length).astype(np.float16)
    data.tofile(args.output)
    print(f"generated {args.length} float16 elements -> {args.output}")


if __name__ == "__main__":
    main()
