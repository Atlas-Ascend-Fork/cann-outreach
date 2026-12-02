#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Relu 算子结果校验脚本。

按照 ReLU 的数值特性（y = max(x, 0) 在 float16 下为精确计算），默认使用
严格比较（rtol = atol = 0）；如需放宽精度，可通过 --rtol / --atol 指定。

用法：
  python3 scripts/verify_result.py output/output_y.bin output/golden.bin

退出码：0 表示校验通过，1 表示校验失败或文件异常。
"""

import argparse
import os
import sys

import numpy as np


def load_bin(path):
    """读取 float16 二进制文件。"""
    if not os.path.isfile(path):
        raise FileNotFoundError("文件不存在: {}".format(path))
    data = np.fromfile(path, dtype=np.float16)
    if data.size == 0:
        raise ValueError("文件为空: {}".format(path))
    return data


def main():
    parser = argparse.ArgumentParser(description="校验 Relu 算子输出与 golden 是否一致")
    parser.add_argument("output", help="算子输出二进制文件，例如 output/output_y.bin")
    parser.add_argument("golden", help="golden 二进制文件，例如 output/golden.bin")
    parser.add_argument("--rtol", type=float, default=0.0, help="相对误差容限，默认 0")
    parser.add_argument("--atol", type=float, default=0.0, help="绝对误差容限，默认 0")
    parser.add_argument("--show", type=int, default=10, help="最多打印的错误元素个数，默认 10")
    args = parser.parse_args()

    try:
        output = load_bin(args.output)
        golden = load_bin(args.golden)
    except (FileNotFoundError, ValueError) as err:
        print("[verify] FAIL: {}".format(err))
        return 1

    if output.size != golden.size:
        print("[verify] FAIL: 元素个数不一致, output = {}, golden = {}".format(
            output.size, golden.size))
        return 1

    close = np.isclose(output, golden, rtol=args.rtol, atol=args.atol, equal_nan=True)
    bad = np.flatnonzero(~close)
    error_ratio = float(bad.size) / float(golden.size)

    if bad.size > 0:
        if args.show > 0:
            print("[verify] 前 {} 个不一致元素:".format(min(bad.size, args.show)))
            for index in bad[:args.show]:
                golden_value = float(golden[index])
                output_value = float(output[index])
                print("  index = {:8d}, golden = {:+.6f}, output = {:+.6f}, diff = {:.6f}".format(
                    int(index), golden_value, output_value,
                    abs(output_value - golden_value)))
        finite = np.isfinite(output) & np.isfinite(golden)
        max_abs_diff = float(np.max(np.abs(output[finite].astype(np.float32) -
                                             golden[finite].astype(np.float32)))) \
            if np.any(finite) else float("nan")
        print("[verify] 错误元素个数 = {}, 错误率 = {:.6f}, 最大绝对误差 = {}".format(
            int(bad.size), error_ratio, max_abs_diff))
        print("[verify] FAIL")
        return 1

    print("[verify] 元素个数 = {}, 最大绝对误差 = 0".format(golden.size))
    print("[verify] PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
