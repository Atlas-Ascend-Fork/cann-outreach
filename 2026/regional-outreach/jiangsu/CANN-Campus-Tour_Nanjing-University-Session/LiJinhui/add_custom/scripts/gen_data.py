#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子测试数据：x、y（float16, ND）及期望结果 expected。"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Generate test data for add_custom")
    parser.add_argument("--shape", default="2,8", help="2 维 shape, 逗号分隔, 如 2,8 (N2,N1)")
    parser.add_argument("--out", default="data", help="输出目录")
    args = parser.parse_args()

    shape = [int(v) for v in args.shape.split(",")]
    assert len(shape) == 2, "shape 必须为 2 维 [N2, N1]"

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(42)
    x = rng.standard_normal(shape).astype(np.float16)
    y = rng.standard_normal(shape).astype(np.float16)
    expected = (x + y).astype(np.float16)

    x.tofile(os.path.join(args.out, "x.bin"))
    y.tofile(os.path.join(args.out, "y.bin"))
    expected.tofile(os.path.join(args.out, "expected.bin"))

    print(f"shape={shape}, dtype=float16")
    print(f"written: {args.out}/x.bin, {args.out}/y.bin, {args.out}/expected.bin")


if __name__ == "__main__":
    main()
