#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py - 为 add_custom 算子生成验证数据（x、y、golden z）。

生成二维 [N2, N1] float16 随机张量 x、y，以及 CPU golden 结果 z = x + y，
保存为 .bin 原始数据（ND 布局、行优先、little-endian）。

用法:
    python3 scripts/gen_data.py                      # 默认 5 组形状
    python3 scripts/gen_data.py --shape 8 2048     # 自定义形状
    python3 scripts/gen_data.py --shape 3 100 --out ./data --seed 7

输出文件（每组形状一个目录）:
    <out>/<n2>x<n1>/x.bin    输入 x
    <out>/<n2>x<n1>/y.bin    输入 y
    <out>/<n2>x<n1>/z_golden.bin  golden 结果（float64 求和后转 float16）
"""

import argparse
import os

import numpy as np

# 默认形状组：覆盖对齐、跨核非对齐、核内尾块、极小、较大等场景
DEFAULT_SHAPES = [
    (8, 2048),    # 对齐：16384 元素，8 核各 2048
    (3, 100),     # 跨核非对齐：300 元素，8 核余数分摊
    (10, 1200),   # 核内尾块：12000 元素，每核 1500 = 1024 + 476
    (1, 1),       # 单元素
    (64, 1000),   # 较大形状
]


def gen_case(n2: int, n1: int, out_dir: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n2, n1)).astype(np.float16)
    y = rng.standard_normal((n2, n1)).astype(np.float16)
    # golden：float64 求和后转回 float16，与 NPU 端 fp16 加法误差最小
    z_golden = (x.astype(np.float64) + y.astype(np.float64)).astype(np.float16)

    case_dir = os.path.join(out_dir, f"{n2}x{n1}")
    os.makedirs(case_dir, exist_ok=True)
    x.tofile(os.path.join(case_dir, "x.bin"))
    y.tofile(os.path.join(case_dir, "y.bin"))
    z_golden.tofile(os.path.join(case_dir, "z_golden.bin"))
    print(f"[gen] [{n2}, {n1}] -> {case_dir} (x/y/z_golden .bin)")


def main() -> int:
    parser = argparse.ArgumentParser(description="generate add_custom verify data")
    parser.add_argument("--shape", nargs=2, type=int, metavar=("N2", "N1"),
                        help="自定义形状，如 --shape 8 2048（可多次使用 --cases 覆盖默认组）")
    parser.add_argument("--cases", nargs=2, type=int, action="append", default=[],
                        metavar=("N2", "N1"), help="追加形状组，可重复指定")
    parser.add_argument("--out", default="./data", help="输出目录，默认 ./data")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，默认 0")
    args = parser.parse_args()

    shapes = list(args.cases)
    if args.shape:
        shapes.append(tuple(args.shape))
    if not shapes:
        shapes = DEFAULT_SHAPES

    for (n2, n1) in shapes:
        if n2 <= 0 or n1 <= 0:
            print(f"[gen] 跳过非法形状 [{n2}, {n1}]")
            continue
        gen_case(n2, n1, args.out, args.seed)

    print("[gen] done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())