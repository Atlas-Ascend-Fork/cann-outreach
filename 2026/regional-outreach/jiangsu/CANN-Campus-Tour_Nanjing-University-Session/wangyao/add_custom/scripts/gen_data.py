#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py — 生成 add_custom 算子的输入数据与标杆结果

产物（写入 --out-dir，默认 scripts/data）：
    x.bin        输入 x，float16，ND，按行优先排列，形状 [N2, N1]
    y.bin        输入 y，同上
    z_golden.bin 标杆结果 z = x + y，float16
    shape.txt    形状信息，供 C++ 调用样例读取（"N2 N1"）
    meta.json    数据描述信息

用法示例：
    python3 scripts/gen_data.py --n2 512 --n1 256
    python3 scripts/gen_data.py --n2 3 --n1 5 --out-dir /tmp/add_custom_data   # 非对齐小 shape
"""

import argparse
import json
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="生成 add_custom 算子的输入数据与标杆结果")
    parser.add_argument("--n2", type=int, default=512, help="shape 第 0 维大小（默认 512）")
    parser.add_argument("--n1", type=int, default=256, help="shape 第 1 维大小（默认 256）")
    parser.add_argument("--out-dir", default=None, help="输出目录，默认 <工程>/scripts/data")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，保证结果可复现")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.n2 <= 0 or args.n1 <= 0:
        raise ValueError("n2 / n1 必须为正整数")

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    x = rng.uniform(-1.0, 1.0, size=(args.n2, args.n1)).astype(np.float16)
    y = rng.uniform(-1.0, 1.0, size=(args.n2, args.n1)).astype(np.float16)

    # float16 加法：先以 float32 精确求和，再一次性舍入到 float16，
    # 与 AI Core 上 half 加法的正确舍入结果一致，可直接作为标杆。
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.tofile(os.path.join(out_dir, "x.bin"))
    y.tofile(os.path.join(out_dir, "y.bin"))
    golden.tofile(os.path.join(out_dir, "z_golden.bin"))

    with open(os.path.join(out_dir, "shape.txt"), "w", encoding="utf-8") as fp:
        fp.write("{} {}\n".format(args.n2, args.n1))

    meta = {
        "op": "add_custom",
        "formula": "z = x + y",
        "shape": [args.n2, args.n1],
        "dtype": "float16",
        "format": "ND",
        "total_length": args.n2 * args.n1,
        "seed": args.seed,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)

    print("[INFO] 数据已生成: {}".format(out_dir))
    print("[INFO] shape = [{}, {}], dtype = float16, total = {} 个元素".format(
        args.n2, args.n1, args.n2 * args.n1))


if __name__ == "__main__":
    main()
