#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子输入数据生成脚本。

生成随机输入张量 x / y（2 维 float16 ND 张量），保存为 .npy 文件，
供 run_test.py 验证脚本使用。

用法:
    python3 scripts/gen_data.py --shape 1024 1024 --outdir ./test_data

输出:
    <outdir>/x.npy   shape=(N2, N1)  dtype=float16
    <outdir>/y.npy   shape=(N2, N1)  dtype=float16
"""
import argparse
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="生成 add_custom 输入数据")
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        default=[1024, 1024],
        metavar=("N2", "N1"),
        help="输入张量形状 [N2, N1]（默认 1024 1024）",
    )
    parser.add_argument("--outdir", type=str, default="./test_data",
                        help="输出目录（默认 ./test_data）")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子（默认 42）")
    return parser.parse_args()


def main():
    args = parse_args()
    n2, n1 = args.shape
    if n2 <= 0 or n1 <= 0:
        raise SystemExit(f"[ERROR] 非法形状: ({n2}, {n1})")
    os.makedirs(args.outdir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    # 取值范围收敛在 [-1, 1]，避免 float16 求和溢出（|x+y| < 2）
    x = rng.uniform(-1.0, 1.0, size=(n2, n1)).astype(np.float16)
    y = rng.uniform(-1.0, 1.0, size=(n2, n1)).astype(np.float16)

    x_path = os.path.join(args.outdir, "x.npy")
    y_path = os.path.join(args.outdir, "y.npy")
    np.save(x_path, x)
    np.save(y_path, y)

    print(f"[INFO] x -> {x_path}  shape={x.shape} dtype={x.dtype}")
    print(f"[INFO] y -> {y_path}  shape={y.shape} dtype={y.dtype}")


if __name__ == "__main__":
    main()
