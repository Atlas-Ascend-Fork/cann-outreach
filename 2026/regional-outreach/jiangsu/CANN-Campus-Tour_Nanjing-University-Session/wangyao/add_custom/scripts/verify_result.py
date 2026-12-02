#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py — 校验 add_custom 算子输出结果

读取 --data-dir 下的 x.bin / y.bin / z.bin（float16，ND，形状 [N2, N1]），
按 z = x + y 重新计算标杆并逐元素比较，输出误差统计与 PASS / FAIL。

用法示例：
    python3 scripts/verify_result.py --data-dir scripts/data
    python3 scripts/verify_result.py --data-dir /tmp/out --rtol 1e-3 --atol 1e-3
"""

import argparse
import os
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="校验 add_custom 算子输出")
    parser.add_argument("--data-dir", default=None,
                        help="数据目录，默认 <工程>/scripts/data")
    parser.add_argument("--actual", default=None,
                        help="算子输出文件名，默认 z.bin")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差阈值，默认 1e-3")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差阈值，默认 1e-3")
    return parser.parse_args()


def load_shape(data_dir):
    shape_file = os.path.join(data_dir, "shape.txt")
    if not os.path.exists(shape_file):
        return None
    with open(shape_file, "r", encoding="utf-8") as fp:
        parts = fp.read().split()
    if len(parts) != 2:
        return None
    return int(parts[0]), int(parts[1])


def main():
    args = parse_args()
    data_dir = args.data_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

    x = np.fromfile(os.path.join(data_dir, "x.bin"), dtype=np.float16)
    y = np.fromfile(os.path.join(data_dir, "y.bin"), dtype=np.float16)
    z = np.fromfile(os.path.join(data_dir, args.actual or "z.bin"), dtype=np.float16)

    if x.size == 0 or x.size != y.size:
        print("[FAIL] 输入数据缺失或 x / y 元素数不一致（x={}, y={}）".format(x.size, y.size))
        return 1
    if z.size != x.size:
        print("[FAIL] 输出元素数 {} 与期望 {} 不一致".format(z.size, x.size))
        return 1

    shape = load_shape(data_dir)
    if shape is not None and shape[0] * shape[1] != x.size:
        print("[FAIL] shape.txt 中 [{}x{}] 与数据元素数 {} 不匹配".format(
            shape[0], shape[1], x.size))
        return 1
    shape_desc = "{}x{}".format(shape[0], shape[1]) if shape else "{} 个元素".format(x.size)

    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    golden_f = golden.astype(np.float32)
    actual_f = z.astype(np.float32)

    # 逐元素误差；inf / nan 按"完全相同"判定
    both_nan = np.isnan(golden_f) & np.isnan(actual_f)
    both_inf = np.isinf(golden_f) & np.isinf(actual_f) & (np.sign(golden_f) == np.sign(actual_f))
    diff = np.abs(actual_f - golden_f)
    tolerance = args.atol + args.rtol * np.abs(golden_f)
    mismatch = (diff > tolerance) & ~both_nan & ~both_inf

    max_diff = float(np.nanmax(diff)) if diff.size else 0.0
    print("[INFO] data dir      : {}".format(data_dir))
    print("[INFO] shape         : {}".format(shape_desc))
    print("[INFO] element count : {}".format(x.size))
    print("[INFO] max abs diff  : {:.6e}".format(max_diff))

    if np.any(mismatch):
        idx = np.nonzero(mismatch)[0][:10]
        print("[INFO] mismatch count: {} / {}".format(int(np.sum(mismatch)), x.size))
        for i in idx:
            print("       index {:>6d}: golden={:>10.5f} actual={:>10.5f}".format(
                int(i), float(golden_f[i]), float(actual_f[i])))
        print("[FAIL] add_custom 结果校验未通过")
        return 1

    print("[PASS] add_custom 结果校验通过（rtol={}, atol={}）".format(args.rtol, args.atol))
    return 0


if __name__ == "__main__":
    sys.exit(main())
