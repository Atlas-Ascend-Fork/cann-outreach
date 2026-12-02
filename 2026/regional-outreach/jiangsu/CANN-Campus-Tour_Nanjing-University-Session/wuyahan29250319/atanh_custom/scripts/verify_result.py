#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比对 AtanhCustom 算子输出与参考结果。

用法示例：
    python3 scripts/verify_result.py --output output/y.bin --golden output/golden.bin

退出码：
    0  校验通过
    1  校验失败（长度不一致或误差超限）
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="比对 AtanhCustom 算子输出")
    parser.add_argument("--output", required=True, help="算子输出文件，例如 output/y.bin")
    parser.add_argument("--golden", required=True, help="参考结果文件，例如 output/golden.bin")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对容差")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对容差")
    return parser.parse_args()


def load(path):
    file_path = Path(path)
    if not file_path.is_file():
        raise SystemExit(f"文件不存在：{file_path}")
    return np.fromfile(file_path, dtype=np.float16)


def main():
    args = parse_args()
    actual = load(args.output)
    expect = load(args.golden)

    if actual.size != expect.size:
        print(f"FAIL: 元素个数不一致，输出 {actual.size}，参考 {expect.size}")
        return 1

    if actual.size == 0:
        print("PASS: 输入为空，无需比较")
        return 0

    actual64 = actual.astype(np.float64)
    expect64 = expect.astype(np.float64)
    abs_err = np.abs(actual64 - expect64)
    ok = np.isclose(actual64, expect64, rtol=args.rtol, atol=args.atol)

    max_abs = float(abs_err.max())
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(expect64) > 0, abs_err / np.abs(expect64), 0.0)
    max_rel = float(rel.max())
    bad = int((~ok).sum())

    print(f"元素个数   : {actual.size}")
    print(f"最大绝对误差: {max_abs:.6e}")
    print(f"最大相对误差: {max_rel:.6e}")
    print(f"超差元素个数: {bad} (rtol={args.rtol}, atol={args.atol})")

    if bad == 0:
        print("PASS")
        return 0

    first_bad = int(np.argmax(~ok))
    print(f"首个超差位置: index={first_bad}，输出={actual[first_bad]}，参考={expect[first_bad]}")
    print("FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
