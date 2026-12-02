#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AddCustom 算子结果比对脚本

比对算子实际输出与黄金输出（均为 float16 二进制文件），
打印最大绝对误差与 PASS/FAIL 结论。

用法:
    python3 scripts/compare_outputs.py <actual.bin> <golden.bin> [--atol 1e-3] [--rtol 1e-3]

示例:
    python3 scripts/compare_outputs.py scripts/data/z_actual.bin scripts/data/z_golden.bin
    python3 scripts/compare_outputs.py scripts/data/npu_z.bin scripts/data/z_golden.bin
"""
import argparse
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="比对两个 float16 二进制结果文件")
    parser.add_argument("actual", help="实际输出文件（float16 .bin）")
    parser.add_argument("golden", help="黄金输出文件（float16 .bin）")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差容忍度，默认 1e-3")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差容忍度，默认 1e-3")
    args = parser.parse_args()

    actual = np.fromfile(args.actual, dtype=np.float16).astype(np.float32)
    golden = np.fromfile(args.golden, dtype=np.float16).astype(np.float32)

    if actual.size == 0 or golden.size == 0:
        print("[FAIL] 结果文件为空")
        sys.exit(1)
    if actual.size != golden.size:
        print("[FAIL] 元素个数不一致: actual=%d, golden=%d" % (actual.size, golden.size))
        sys.exit(1)

    diff = np.abs(actual - golden)
    max_abs_diff = float(diff.max())
    mismatch = ~np.isclose(actual, golden, atol=args.atol, rtol=args.rtol)
    bad_count = int(mismatch.sum())

    print("比对元素个数 : %d" % actual.size)
    print("最大绝对误差 : %.6f" % max_abs_diff)
    print("误差容忍度   : atol=%g, rtol=%g" % (args.atol, args.rtol))
    if bad_count == 0:
        print("[PASS] 结果比对通过")
        sys.exit(0)

    print("[FAIL] %d 个元素超出容忍度，前若干个如下:" % bad_count)
    for idx in np.flatnonzero(mismatch)[:10]:
        print("    index=%d, actual=%.6f, golden=%.6f" % (idx, actual[idx], golden[idx]))
    sys.exit(1)


if __name__ == "__main__":
    main()
