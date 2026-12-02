#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py — 为 add_custom 算子生成测试数据。

生成两个 shape 为 [N2, N1]、dtype 为 float16 的随机张量 x、y，
并计算参考结果 z = x + y，保存为 .npy 文件，供后续验证使用。

用法：
    python3 gen_data.py [--shape 8 16] [--outdir ./data]
"""

import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="generate test data for add_custom")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 16],
                        help="tensor shape [N2, N1], default: 8 16")
    parser.add_argument("--outdir", type=str, default="./data",
                        help="output directory, default: ./data")
    args = parser.parse_args()

    n2, n1 = args.shape
    os.makedirs(args.outdir, exist_ok=True)

    rng = np.random.default_rng(42)
    x = rng.standard_normal((n2, n1)).astype(np.float16)
    y = rng.standard_normal((n2, n1)).astype(np.float16)
    z = x + y  # float16 参考结果

    np.save(os.path.join(args.outdir, "x.npy"), x)
    np.save(os.path.join(args.outdir, "y.npy"), y)
    np.save(os.path.join(args.outdir, "z_ref.npy"), z)

    print(f"[INFO] shape = [{n2}, {n1}], dtype = float16")
    print(f"[INFO] saved x.npy, y.npy, z_ref.npy to {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
