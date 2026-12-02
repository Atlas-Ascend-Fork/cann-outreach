#!/usr/bin/env python3
"""生成 add_custom 算子的 float16 输入数据与 golden 结果。

输出文件（默认写入 ./data）：
    input_x.bin   shape=[N2, N1] 的 float16 输入 x
    input_y.bin   shape=[N2, N1] 的 float16 输入 y
    golden_z.bin  float32 精度下相加后再转回 float16 的参考结果

用法示例：
    python3 scripts/gen_data.py --shape 4 8 --out-dir ./data
"""
import argparse
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Generate float16 inputs and golden for add_custom.")
    parser.add_argument(
        "--shape", nargs=2, type=int, default=[4, 8], metavar=("N2", "N1"),
        help="2-D tensor shape [N2, N1], default: 4 8",
    )
    parser.add_argument("--out-dir", default="./data", help="output directory, default: ./data")
    parser.add_argument("--seed", type=int, default=0, help="random seed, default: 0")
    parser.add_argument("--low", type=float, default=-2.0, help="lower bound of random values")
    parser.add_argument("--high", type=float, default=2.0, help="upper bound of random values")
    return parser.parse_args()


def main():
    args = parse_args()
    n2, n1 = args.shape
    if n2 <= 0 or n1 <= 0:
        raise SystemExit("[ERROR] shape 的两个维度都必须为正整数。")

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    shape = (n2, n1)

    x = rng.uniform(args.low, args.high, size=shape).astype(np.float16)
    y = rng.uniform(args.low, args.high, size=shape).astype(np.float16)
    # 以 float32 作为中间精度，避免 float16 直接相加带来的额外舍入误差。
    z = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.tofile(os.path.join(args.out_dir, "input_x.bin"))
    y.tofile(os.path.join(args.out_dir, "input_y.bin"))
    z.tofile(os.path.join(args.out_dir, "golden_z.bin"))

    print(f"[INFO] shape = [{n2}, {n1}], elements = {n2 * n1}")
    print(f"[INFO] data written to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
