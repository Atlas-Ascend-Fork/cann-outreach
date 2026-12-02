#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py — 生成 add_custom 算子验证所需的输入与期望输出数据

生成文件（保存在指定输出目录）：
    x.npy        : 输入张量 x，float16，shape [N2, N1]
    y.npy        : 输入张量 y，float16，shape [N2, N1]
    golden_z.npy : 期望输出 z = x + y（float32 精度保存）

用法：
    python3 gen_data.py --n1 2048 --n2 8 --out_dir ./output
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="generate data for add_custom verification")
    parser.add_argument("--n1", type=int, default=2048, help="dim 1 size")
    parser.add_argument("--n2", type=int, default=8, help="dim 2 size")
    parser.add_argument("--out_dir", type=str, default="./output", help="output directory")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    np.random.seed(args.seed)
    shape = (args.n2, args.n1)

    # float16 表示范围内生成随机数，避免溢出
    x = np.random.uniform(-2.0, 2.0, size=shape).astype(np.float16)
    y = np.random.uniform(-2.0, 2.0, size=shape).astype(np.float16)
    golden_z = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "x.npy"), x)
    np.save(os.path.join(args.out_dir, "y.npy"), y)
    np.save(os.path.join(args.out_dir, "golden_z.npy"), golden_z)

    print("[gen_data] shape = {}".format(list(shape)))
    print("[gen_data] saved: x.npy, y.npy, golden_z.npy -> {}".format(args.out_dir))


if __name__ == "__main__":
    main()
