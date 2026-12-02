#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py —— 生成 Gcd123 算子 NPU 测试数据与 golden 参考数据。

用法：
    python3 gen_data.py [--out-dir scripts/data]

每个 case 输出：
    <out-dir>/<case>/self.bin      # float16，shape = self_shape
    <out-dir>/<case>/other.bin     # float16，shape = other_shape
    <out-dir>/<case>/golden.bin    # float16，shape = broadcast(self, other)
    <out-dir>/<case>/shape_info.txt

数值均为 float16 内可精确表示的整数（<= 2048），保证 golden 与
NPU 输出逐位一致。覆盖同 shape、标量广播、逐维广播与含零值用例。
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import gcd123_reference

# (case 名, self_shape, other_shape, 数值范围 [lo, hi])
CASES = [
    ("case1_same_shape",   (4, 3, 2, 2), (4, 3, 2, 2), (1, 1024)),
    ("case2_scalar_bcast", (4, 3, 2, 2), (1, 1, 1, 1), (1, 1024)),
    ("case3_dim_bcast",    (4, 1, 2, 1), (1, 3, 1, 2), (1, 1024)),
    ("case4_bcast_rev",    (1, 1, 1, 1), (2, 3, 4, 5), (1, 1024)),
    ("case5_with_zeros",   (4, 3, 2, 2), (4, 3, 2, 2), (0, 512)),
    ("case6_wide",         (8, 4, 2, 3), (8, 1, 2, 3), (1, 2048)),
]


def gen_case(name, self_shape, other_shape, value_range, seed, out_dir):
    lo, hi = value_range
    rng = np.random.RandomState(seed)
    self_t = rng.randint(lo, hi + 1, size=self_shape).astype(np.float16)
    other_t = rng.randint(lo, hi + 1, size=other_shape).astype(np.float16)
    golden_t = gcd123_reference(self_t, other_t)

    case_dir = os.path.join(out_dir, name)
    os.makedirs(case_dir, exist_ok=True)
    self_t.tofile(os.path.join(case_dir, "self.bin"))
    other_t.tofile(os.path.join(case_dir, "other.bin"))
    golden_t.tofile(os.path.join(case_dir, "golden.bin"))

    out_shape = golden_t.shape
    with open(os.path.join(case_dir, "shape_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"case: {name}\n")
        f.write(f"self_shape:  {list(self_shape)}\n")
        f.write(f"other_shape: {list(other_shape)}\n")
        f.write(f"out_shape:   {list(out_shape)}\n")
        f.write("dtype: float16, format: ND\n")
    return out_shape


def main():
    parser = argparse.ArgumentParser(description="Gcd123 测试数据生成")
    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    parser.add_argument("--out-dir", default=default_out,
                        help="输出目录（默认 scripts/data）")
    args = parser.parse_args()

    for idx, (name, ss, os_, vr) in enumerate(CASES):
        out_shape = gen_case(name, ss, os_, vr, seed=42 + idx, out_dir=args.out_dir)
        print(f"[gen] {name}: self={list(ss)} other={list(os_)} out={list(out_shape)}")
    print(f"测试数据已生成到: {args.out_dir}")


if __name__ == "__main__":
    main()
