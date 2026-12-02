#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子测试数据生成脚本。

为每组用例生成 (fp16, ND, 4 维) 数据：
  - self.bin / other.bin : 输入数据
  - golden.bin           : 黄金输出，与 kernel 语义一致：
                            out[i] = gcd(round|self[i]|, round|other[i]|)
    （整数域欧几里得 GCD；gcd(0, a) = |a|, gcd(0, 0) = 0）

数据默认取 0~200 的整数（fp16 可精确表示），并有意包含 0，以覆盖
gcd(a, 0) = |a|、gcd(0, 0) = 0 等边界情形。

用法：
  python3 gen_data.py                                   # 生成全部内置用例
  python3 gen_data.py --case 1                          # 只生成 case1
  python3 gen_data.py --self 1,3,4,1 --other 2,1,4,8    # 自定义 shape
  python3 gen_data.py --outdir ./test_data              # 指定输出目录
"""
import argparse
import math
import os
import sys

import numpy as np

# 内置用例 (self_shape, other_shape, 说明)
CASES = [
    ([2, 2, 2, 16], [2, 2, 2, 16],   "case1: shape 完全一致"),
    ([1, 1, 1, 1],  [2, 3, 4, 8],    "case2: self 为标量，整张广播"),
    ([1, 3, 4, 1],  [2, 1, 4, 8],    "case3: 双端逐维 broadcast"),
    ([2, 1, 1, 8],  [1, 3, 4, 1],    "case4: 两端互补 broadcast, out=[2,3,4,8]"),
    ([1, 1, 1, 10], [1, 1, 1, 10],   "case5: 小 shape，覆盖 0 值边界"),
    ([1, 1, 1, 63], [1, 1, 1, 63],   "case6: N1 非 32 对齐"),
    ([4, 8, 8, 32], [4, 8, 8, 32],   "case7: 大张量，覆盖多核切分"),
]


def broadcast_out_shape(shape_a, shape_b):
    """按标准 broadcast 规则计算输出 shape，不可广播则抛异常。"""
    out = []
    for a, b in zip(shape_a, shape_b):
        if a == b:
            out.append(a)
        elif a == 1:
            out.append(b)
        elif b == 1:
            out.append(a)
        else:
            raise ValueError("shapes not broadcastable: %s vs %s" % (shape_a, shape_b))
    return out


def abs_int_round(v):
    """与 kernel 的 HalfToAbsInt 一致：|round-half-away-from-zero(v)|。"""
    v = float(v)
    if v != v:          # NaN
        return 0
    a = abs(v)
    if a > 65504.0:     # +/-Inf 截断到 float16 最大值
        return 65504
    return int(math.floor(a + 0.5))


def int_gcd(a, b):
    a = abs_int_round(a)
    b = abs_int_round(b)
    while b != 0:
        a, b = b, a % b
    return a


def gen_case(self_shape, other_shape, outdir, seed=42, value_max=200):
    rng = np.random.default_rng(seed)
    out_shape = broadcast_out_shape(self_shape, other_shape)

    self_arr = rng.integers(0, value_max + 1, size=self_shape).astype(np.float64)
    other_arr = rng.integers(0, value_max + 1, size=other_shape).astype(np.float64)

    # 黄金输出：broadcast 后逐元素整数 GCD（与 kernel 语义一致）
    self_b = np.broadcast_to(self_arr, out_shape)
    other_b = np.broadcast_to(other_arr, out_shape)
    golden = np.empty(out_shape, dtype=np.float64)
    for idx in np.ndindex(out_shape):
        golden[idx] = int_gcd(self_b[idx], other_b[idx])

    os.makedirs(outdir, exist_ok=True)
    self_arr.astype(np.float16).tofile(os.path.join(outdir, "self.bin"))
    other_arr.astype(np.float16).tofile(os.path.join(outdir, "other.bin"))
    golden.astype(np.float16).tofile(os.path.join(outdir, "golden.bin"))

    with open(os.path.join(outdir, "shape_info.txt"), "w") as f:
        f.write("self_shape=%s\n" % list(self_shape))
        f.write("other_shape=%s\n" % list(other_shape))
        f.write("out_shape=%s\n" % out_shape)

    print("[gen] %s self=%s other=%s -> out=%s"
          % (outdir, list(self_shape), list(other_shape), out_shape))
    return out_shape


def main():
    parser = argparse.ArgumentParser(description="gcd123 test data generator")
    parser.add_argument("--case", type=int, default=0,
                        help="内置用例编号(1..N)，0 表示全部")
    parser.add_argument("--self", type=str, default=None,
                        help="self 的 shape，如 1,3,4,1")
    parser.add_argument("--other", type=str, default=None,
                        help="other 的 shape，如 2,1,4,8")
    parser.add_argument("--outdir", type=str, default="./test_data",
                        help="输出目录（默认 ./test_data）")
    args = parser.parse_args()

    if args.self is not None and args.other is not None:
        self_shape = [int(x) for x in args.self.split(",")]
        other_shape = [int(x) for x in args.other.split(",")]
        if len(self_shape) != 4 or len(other_shape) != 4:
            print("[gen] ERROR: shape must be 4-D, e.g. 1,3,4,1")
            sys.exit(1)
        gen_case(self_shape, other_shape, args.outdir)
    elif args.case > 0:
        if args.case > len(CASES):
            print("[gen] ERROR: case %d not found (1..%d)" % (args.case, len(CASES)))
            sys.exit(1)
        shape_s, shape_o, _desc = CASES[args.case - 1]
        gen_case(shape_s, shape_o, os.path.join(args.outdir, "case%d" % args.case))
    else:
        for idx, (shape_s, shape_o, _desc) in enumerate(CASES):
            gen_case(shape_s, shape_o, os.path.join(args.outdir, "case%d" % (idx + 1)))


if __name__ == "__main__":
    main()
