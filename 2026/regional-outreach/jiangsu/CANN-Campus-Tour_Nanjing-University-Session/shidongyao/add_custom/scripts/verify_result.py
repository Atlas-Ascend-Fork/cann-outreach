#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比对 add_custom 算子输出 z.bin 与 numpy 期望结果 x + y。"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="verify add_custom result")
    parser.add_argument("--shape", type=str, default="8,2048", help="2 维形状，如 8,2048")
    parser.add_argument("--dir", type=str, default="./input", help="x/y/z 数据所在目录")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差阈值")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差阈值")
    args = parser.parse_args()

    shape = [int(dim) for dim in args.shape.split(",")]

    x = np.fromfile(os.path.join(args.dir, "x.bin"), dtype=np.float16)
    y = np.fromfile(os.path.join(args.dir, "y.bin"), dtype=np.float16)
    z = np.fromfile(os.path.join(args.dir, "z.bin"), dtype=np.float16)

    assert x.size == y.size and x.size == z.size, "数据规模不一致: x={}, y={}, z={}".format(
        x.size, y.size, z.size)

    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    z = z.reshape(shape)
    golden = golden.reshape(shape)

    ok = np.allclose(z, golden, rtol=args.rtol, atol=args.atol)
    max_err = np.max(np.abs(z.astype(np.float32) - golden.astype(np.float32)))

    if ok:
        print("PASS: 输出与期望结果一致 (max abs error = {:.6f})".format(max_err))
    else:
        print("FAIL: 输出与期望结果不一致 (max abs error = {:.6f})".format(max_err))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
