#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py — atanh 算子测试数据生成

在 --out-dir 下生成两个文件：
  - input.bin  : float16 输入，shape [N4, N3, N2, N1]（缺省 2,3,4,5），
                 取值范围 (-0.99, 0.99) 并混入边界特征点（避开 atanh 在 x=±1 的奇点）
  - golden.bin : float32 真值，golden[i] = atanh(input[i])（float64 计算后转 float32）

用法：
  python3 gen_data.py [--shape 2,3,4,5] [--out-dir build/data] [--seed 42]
"""

import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="生成 atanh 算子测试数据")
    parser.add_argument("--shape", default="2,3,4,5",
                        help="4 维 shape，逗号分隔，如 2,3,4,5（默认 2,3,4,5）")
    parser.add_argument("--out-dir", default=".", help="输出目录（默认当前目录）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    args = parser.parse_args()

    shape = [int(x) for x in args.shape.split(",")]
    if len(shape) != 4 or any(s <= 0 for s in shape):
        raise SystemExit(f"[gen_data] 非法 shape: {shape}（需要 4 个正整数）")
    n = int(np.prod(shape))

    # 边界特征点（均在 (-1, 1) 内，覆盖 0 / ±0.5 / 靠近奇点区域）
    special = [-0.99, 0.99, 0.5, -0.5, 0.0, 0.123, -0.123, 0.98, -0.98]
    special = special[:n]
    rng = np.random.default_rng(args.seed)
    rest = n - len(special)
    if rest > 0:
        vals = np.concatenate([np.asarray(special, dtype=np.float64),
                               rng.uniform(-0.99, 0.99, size=rest)])
    else:
        vals = np.asarray(special, dtype=np.float64)

    # 量化为 float16（与算子真实输入精度一致），真值按 float64 计算
    x16 = vals.astype(np.float16)
    golden = np.arctanh(x16.astype(np.float64)).astype(np.float32)

    os.makedirs(args.out_dir, exist_ok=True)
    in_path = os.path.join(args.out_dir, "input.bin")
    gold_path = os.path.join(args.out_dir, "golden.bin")
    x16.tofile(in_path)
    golden.tofile(gold_path)
    print(f"[gen_data] shape={shape} n={n}")
    print(f"[gen_data] input.bin : {n * 2} bytes (float16)")
    print(f"[gen_data] golden.bin: {n * 4} bytes (float32)")


if __name__ == "__main__":
    main()
