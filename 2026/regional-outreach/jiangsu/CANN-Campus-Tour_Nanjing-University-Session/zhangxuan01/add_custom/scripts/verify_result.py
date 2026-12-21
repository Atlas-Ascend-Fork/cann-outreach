#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子结果比对脚本。

将算子实际输出（float16 二进制）与 golden 结果逐元素比对，输出最大误差与
PASS / FAIL 结论。判定条件：|actual - expected| <= atol + rtol * |expected|。

用法：
    # 直接用输入现场计算 golden
    python3 scripts/verify_result.py --x data/input_x.bin --y data/input_y.bin \\
        --output data/output_z.bin

    # 或使用已生成的 golden 文件
    python3 scripts/verify_result.py --golden data/golden_z.bin --output data/output_z.bin

退出码：0 = 通过，1 = 不一致，2 = 输入文件异常。
"""

import argparse
import os
import sys

import numpy as np

from golden import add_golden


def parse_args():
    parser = argparse.ArgumentParser(description="比对 add_custom 算子输出与 golden 结果")
    parser.add_argument("--x", default="./data/input_x.bin", help="输入 x 的二进制文件")
    parser.add_argument("--y", default="./data/input_y.bin", help="输入 y 的二进制文件")
    parser.add_argument("--output", required=True, help="算子输出 z 的二进制文件")
    parser.add_argument("--golden", default=None,
                        help="golden 结果文件；缺省时由 --x / --y 现场计算")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差阈值，默认 1e-3")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差阈值，默认 1e-3")
    return parser.parse_args()


def load_fp16(path):
    if not os.path.isfile(path):
        raise FileNotFoundError("文件不存在: %s" % path)
    data = np.fromfile(path, dtype=np.float16)
    if data.size == 0:
        raise ValueError("文件为空: %s" % path)
    return data


def main():
    args = parse_args()
    try:
        actual = load_fp16(args.output)
        if args.golden:
            expected = load_fp16(args.golden)
        else:
            expected = add_golden(load_fp16(args.x), load_fp16(args.y))
    except (FileNotFoundError, ValueError) as exc:
        print("[ERROR] %s" % exc, file=sys.stderr)
        return 2

    if actual.size != expected.size:
        print("[FAIL] 元素个数不一致: output=%d, golden=%d" % (actual.size, expected.size))
        return 1

    actual32 = actual.astype(np.float32)
    expected32 = expected.astype(np.float32)
    diff = np.abs(actual32 - expected32)
    tolerance = args.atol + args.rtol * np.abs(expected32)
    badIndex = np.flatnonzero(diff > tolerance)

    print("元素个数      : %d" % actual.size)
    print("最大绝对误差  : %.6e" % float(diff.max()))
    print("超出容差元素数: %d" % badIndex.size)

    if badIndex.size == 0:
        print("[PASS] add_custom 输出与 golden 一致 (rtol=%g, atol=%g)" % (args.rtol, args.atol))
        return 0

    firstBad = int(badIndex[0])
    print("首个不匹配元素: index=%d, actual=%.6f, expected=%.6f"
          % (firstBad, actual32[firstBad], expected32[firstBad]))
    print("[FAIL] add_custom 输出与 golden 不一致")
    return 1


if __name__ == "__main__":
    sys.exit(main())
