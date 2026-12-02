#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子结果比对脚本。

将算子实际输出 z.bin 与金标 golden.bin 逐元素比较，
相对误差/绝对误差满足容差即认为通过；退出码 0 表示通过。

用法:
    python3 verify_result.py --actual ./data/z.bin --golden ./data/golden.bin
"""
import argparse
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom result verifier")
    parser.add_argument("--actual", type=str, required=True,
                        help="算子实际输出文件 z.bin")
    parser.add_argument("--golden", type=str, required=True,
                        help="金标结果文件 golden.bin")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对容差")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对容差")
    return parser.parse_args()


def main():
    args = parse_args()
    actual = np.fromfile(args.actual, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)

    if actual.size != golden.size:
        print("[FAIL] 元素个数不一致: actual={} golden={}".format(
            actual.size, golden.size))
        sys.exit(1)

    if actual.size == 0:
        print("[FAIL] 输出为空")
        sys.exit(1)

    diff = np.abs(actual.astype(np.float32) - golden.astype(np.float32))
    max_diff = float(diff.max())
    passed = np.allclose(actual.astype(np.float32),
                         golden.astype(np.float32),
                         rtol=args.rtol, atol=args.atol)

    if passed:
        print("[PASS] max_diff = {:.6g} (rtol={}, atol={})".format(
            max_diff, args.rtol, args.atol))
        sys.exit(0)
    else:
        print("[FAIL] max_diff = {:.6g} 超出容差 (rtol={}, atol={})".format(
            max_diff, args.rtol, args.atol))
        sys.exit(1)


if __name__ == "__main__":
    main()
