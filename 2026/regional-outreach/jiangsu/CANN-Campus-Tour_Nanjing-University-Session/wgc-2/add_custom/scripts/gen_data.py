#!/usr/bin/env python3
"""生成 AddCustom 算子测试数据。

生成 float16 小端二进制文件: x.bin、y.bin(算子输入)与 golden.bin(期望输出 z = x + y)。

用法示例:
    python3 gen_data.py --shape 8 2048 --out ./data
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="生成 AddCustom 算子测试数据")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 2048],
                        metavar=("N2", "N1"), help="二维输入形状 [N2, N1], 默认 8 2048")
    parser.add_argument("--out", default="./data", help="数据输出目录, 默认 ./data")
    parser.add_argument("--seed", type=int, default=42, help="随机数种子")
    args = parser.parse_args()

    n2, n1 = args.shape
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((n2, n1)).astype(np.float16)
    y = rng.standard_normal((n2, n1)).astype(np.float16)
    z = (x + y).astype(np.float16)  # 期望输出: z = x + y

    os.makedirs(args.out, exist_ok=True)
    x.astype("<f2").tofile(os.path.join(args.out, "x.bin"))
    y.astype("<f2").tofile(os.path.join(args.out, "y.bin"))
    z.astype("<f2").tofile(os.path.join(args.out, "golden.bin"))
    print(f"已生成 shape=[{n2}, {n1}] 的测试数据:")
    print(f"  {args.out}/x.bin      (算子输入 x)")
    print(f"  {args.out}/y.bin      (算子输入 y)")
    print(f"  {args.out}/golden.bin (期望输出 z = x + y)")


if __name__ == "__main__":
    main()
