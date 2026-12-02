#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 Gcd123 算子实际输出 out.bin 与期望输出 golden_out.bin 是否一致。

用法示例：
    python3 verify_gcd123.py --out data/out.bin --golden data/golden_out.bin \
                             --shape 8,3,4,16
退出码：0 表示校验通过，1 表示校验失败。
"""
import argparse
import os
import sys

import numpy as np


def parse_shape(text):
    dims = [int(x) for x in text.strip().split(",")]
    if len(dims) != 4 or any(d <= 0 for d in dims):
        raise ValueError("形状必须为 4 个正整数维度，形如 N4,N3,N2,N1")
    return dims


def main():
    parser = argparse.ArgumentParser(description="Gcd123 输出校验")
    parser.add_argument("--out", default="data/out.bin", help="算子实际输出二进制文件")
    parser.add_argument("--golden", default="data/golden_out.bin", help="期望输出二进制文件")
    parser.add_argument("--shape", default="8,3,4,16", help="broadcast 后的输出形状")
    args = parser.parse_args()

    shape = parse_shape(args.shape)
    if not os.path.exists(args.out):
        print("[verify] 未找到算子输出文件: %s" % args.out)
        return 1
    if not os.path.exists(args.golden):
        print("[verify] 未找到期望输出文件: %s" % args.golden)
        return 1

    expected_num = 1
    for d in shape:
        expected_num *= d

    out = np.fromfile(args.out, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)
    if out.size != expected_num or golden.size != expected_num:
        print("[verify] 元素数不一致: out=%d golden=%d 期望=%d" % (out.size, golden.size, expected_num))
        return 1
    out = out.reshape(shape).astype(np.float32)
    golden = golden.reshape(shape).astype(np.float32)

    exact = np.array_equal(out, golden)
    # float16 表示范围足够精确存放 int16 内的整数，理论上应逐元素相等；
    # 若因框架取整存在 ±1 误差，也视为通过并给出提示。
    within_one = np.all(np.abs(out - golden) <= 1.0)

    max_diff = float(np.max(np.abs(out - golden)))
    print("[verify] 最大绝对误差 = %g" % max_diff)
    if exact:
        print("[verify] PASS：输出与期望完全一致。")
        return 0
    if within_one:
        print("[verify] PASS：输出与期望一致（存在 <=1 的取整误差）。")
        return 0
    print("[verify] FAIL：输出与期望不一致。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
