#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py — add_custom 算子测试数据生成脚本

生成 float16 类型的输入 x、y 以及期望输出 golden（z = x + y），
保存为二进制文件供算子验证使用。

用法：
    python3 gen_data.py --shape 8,16 --out ./data
"""
import argparse
import os

import numpy as np


def parse_shape(shape_str):
    """将 "8,16" 形式的字符串解析为 shape 元组"""
    shape = tuple(int(d) for d in shape_str.split(","))
    if len(shape) != 2:
        raise ValueError("add_custom is a 2-dim operator, shape must be like 'N2,N1'")
    if any(d <= 0 for d in shape):
        raise ValueError("each dim must be positive")
    return shape


def main():
    parser = argparse.ArgumentParser(description="Generate test data for add_custom operator")
    parser.add_argument("--shape", type=str, default="8,16",
                        help="2-dim shape of the tensors, e.g. 8,16 (default: 8,16)")
    parser.add_argument("--out", type=str, default="./data",
                        help="output directory for binary files (default: ./data)")
    parser.add_argument("--seed", type=int, default=None,
                        help="optional random seed for reproducibility")
    args = parser.parse_args()

    shape = parse_shape(args.shape)
    if args.seed is not None:
        np.random.seed(args.seed)

    # 生成输入并计算期望结果，float16 类型与算子定义一致
    x = np.random.uniform(-10, 10, size=shape).astype(np.float16)
    y = np.random.uniform(-10, 10, size=shape).astype(np.float16)
    golden = (x + y).astype(np.float16)

    os.makedirs(args.out, exist_ok=True)
    x.tofile(os.path.join(args.out, "input_x.bin"))
    y.tofile(os.path.join(args.out, "input_y.bin"))
    golden.tofile(os.path.join(args.out, "golden.bin"))

    print("[INFO] shape          = {}".format(shape))
    print("[INFO] dtype          = float16")
    print("[INFO] input_x.bin    -> {}".format(os.path.join(args.out, "input_x.bin")))
    print("[INFO] input_y.bin    -> {}".format(os.path.join(args.out, "input_y.bin")))
    print("[INFO] golden.bin     -> {}".format(os.path.join(args.out, "golden.bin")))
    print("[INFO] Data generation finished.")


if __name__ == "__main__":
    main()
