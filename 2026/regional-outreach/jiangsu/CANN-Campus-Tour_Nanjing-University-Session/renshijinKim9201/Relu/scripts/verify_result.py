#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py —— 比对算子实际输出与黄金结果

输入为两个二进制文件（float16、ND 连续存储，元素个数必须一致）：
    golden_y.bin : numpy 计算的参考结果
    output_y.bin : 算子（NPU / CPU 调试）跑出来的结果

判定规则：
    |actual - golden| <= atol + rtol * |golden|
    Relu 是精确运算，默认 atol = 0，即要求逐元素完全一致。

用法：
    python3 verify_result.py --golden build_out/testdata/golden_y.bin \\
                             --actual build_out/testdata/output_y.bin
    python3 verify_result.py --golden ... --actual ... --atol 1e-3
"""

import argparse
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="比对 Relu 算子输出与黄金结果")
    parser.add_argument("--golden", required=True, help="黄金结果 bin 文件")
    parser.add_argument("--actual", required=True, help="算子实际输出 bin 文件")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"], help="数据类型")
    parser.add_argument("--atol", type=float, default=0.0, help="绝对误差容限，默认 0")
    parser.add_argument("--rtol", type=float, default=0.0, help="相对误差容限，默认 0")
    args = parser.parse_args()

    if not os.path.isfile(args.golden):
        print("[ERROR] 找不到 golden 文件：%s" % args.golden)
        return 1
    if not os.path.isfile(args.actual):
        print("[ERROR] 找不到 actual 文件：%s" % args.actual)
        return 1

    dtype = np.float16 if args.dtype == "float16" else np.float32
    golden = np.fromfile(args.golden, dtype=dtype)
    actual = np.fromfile(args.actual, dtype=dtype)

    if golden.size != actual.size:
        print("[FAIL] 元素个数不一致：golden=%d, actual=%d" % (golden.size, actual.size))
        return 1
    if golden.size == 0:
        print("[FAIL] 数据为空")
        return 1

    g = golden.astype(np.float32)
    a = actual.astype(np.float32)

    diff = np.abs(a - g)
    tol = args.atol + args.rtol * np.abs(g)
    bad = diff > tol
    bad_num = int(np.count_nonzero(bad))

    print("[verify] 元素个数   : %d" % golden.size)
    print("[verify] 最大绝对误差: %.6g" % float(diff.max()))
    print("[verify] 平均绝对误差: %.6g" % float(diff.mean()))
    print("[verify] 超差元素数  : %d" % bad_num)

    if bad_num > 0:
        idx = np.flatnonzero(bad)[:10]
        print("[verify] 前 %d 个超差位置：" % idx.size)
        for i in idx:
            print("         index=%d  golden=%.6f  actual=%.6f" % (i, float(g[i]), float(a[i])))
        print("[FAIL] 结果不一致")
        return 1

    print("[PASS] 结果一致（atol=%g, rtol=%g）" % (args.atol, args.rtol))
    return 0


if __name__ == "__main__":
    sys.exit(main())
