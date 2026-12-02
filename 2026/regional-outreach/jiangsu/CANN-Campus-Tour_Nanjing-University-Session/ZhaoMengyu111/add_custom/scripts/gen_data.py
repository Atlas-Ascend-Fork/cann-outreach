#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py —— add_custom 算子测试数据生成脚本

生成三个文件（float16 按 little-endian 存储）：
    <out_dir>/x.bin       输入张量 x，默认全 1.0（可自定义范围）
    <out_dir>/y.bin       输入张量 y，默认全 2.0
    <out_dir>/z_gold.bin  期望输出 golden 数据（x + y）

用法：
    python scripts/gen_data.py --shape 8 2048 --out data
    python scripts/gen_data.py --shape 4 4096 --out data \
        --x-low -2.0 --x-high 2.0 --y-low -2.0 --y-high 2.0 --seed 42
"""
import argparse
import os
import sys

try:
    import numpy as np
except ImportError:
    sys.exit("ERROR: 需要依赖 numpy，请先安装：pip install numpy")


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom 测试数据生成")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("N2", "N1"),
                        default=[8, 2048], help="二维张量形状 [N2, N1]")
    parser.add_argument("--out", type=str, default="data", help="输出目录（默认 data）")
    parser.add_argument("--x-low", type=float, default=1.0, help="x 随机下界（固定值时两者相等）")
    parser.add_argument("--x-high", type=float, default=1.0, help="x 随机上界")
    parser.add_argument("--y-low", type=float, default=2.0, help="y 随机下界（固定值时两者相等）")
    parser.add_argument("--y-high", type=float, default=2.0, help="y 随机上界")
    parser.add_argument("--seed", type=int, default=0, help="随机数种子")
    return parser.parse_args()


def main():
    args = parse_args()
    n2, n1 = args.shape
    total = n2 * n1
    if total <= 0:
        sys.exit("ERROR: shape 必须为正整数")

    rng = np.random.default_rng(args.seed)
    if args.x_low == args.x_high:
        x = np.full(total, args.x_low, dtype=np.float16)
    else:
        x = rng.uniform(args.x_low, args.x_high, total).astype(np.float16)
    if args.y_low == args.y_high:
        y = np.full(total, args.y_low, dtype=np.float16)
    else:
        y = rng.uniform(args.y_low, args.y_high, total).astype(np.float16)

    # golden 数据用 float32 计算后再截到 float16，减少截断误差
    z_gold = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    os.makedirs(args.out, exist_ok=True)
    x.tofile(os.path.join(args.out, "x.bin"))
    y.tofile(os.path.join(args.out, "y.bin"))
    z_gold.tofile(os.path.join(args.out, "z_gold.bin"))

    print(f"INFO: shape = [{n2}, {n1}], total = {total}")
    print(f"INFO: 已生成 x.bin / y.bin / z_gold.bin 到目录 {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
