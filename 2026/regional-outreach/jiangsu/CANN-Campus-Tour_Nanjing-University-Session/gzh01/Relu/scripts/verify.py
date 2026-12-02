#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 算子结果验证脚本
将算子实际输出与 numpy 参考结果逐元素比较。
用法: python3 verify.py <output_y.bin> [N4 N3 N2 N1]
默认形状 [16, 16, 16, 16], 输入取 data/input_x.bin
"""
import os
import sys
import numpy as np

SHAPE_DEFAULT = [16, 16, 16, 16]
RTOL = 1e-3
ATOL = 1e-3


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 verify.py <output_y.bin> [N4 N3 N2 N1]")
        sys.exit(1)

    out_path = sys.argv[1]
    shape = [int(v) for v in sys.argv[2:6]] if len(sys.argv) >= 6 else SHAPE_DEFAULT
    total = int(np.prod(shape))

    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    x_path = os.path.join(base, "input_x.bin")
    if not os.path.exists(x_path):
        print("ERROR: input file not found, run scripts/gen_data.py first")
        sys.exit(1)

    x = np.fromfile(x_path, dtype=np.float16)
    y = np.fromfile(out_path, dtype=np.float16)
    if x.size != total or y.size != total:
        print("ERROR: size mismatch, expect %d, x=%d, y=%d" % (total, x.size, y.size))
        sys.exit(1)

    x = x.reshape(shape)
    y = y.reshape(shape)
    golden = np.maximum(x, np.zeros_like(x))

    ok = np.allclose(y, golden, rtol=RTOL, atol=ATOL)
    diff = np.abs(y.astype(np.float32) - golden.astype(np.float32)).max()

    print("shape      :", shape)
    print("max absdiff:", diff)
    if ok:
        print("PASS: Relu output matches reference")
    else:
        bad = np.argwhere(y != golden)[:10]
        print("FAIL: mismatched positions (up to 10):")
        for idx in bad:
            print("  idx=%s x=%s y=%s expect=%s" % (tuple(idx), x[tuple(idx)], y[tuple(idx)], golden[tuple(idx)]))
        sys.exit(1)


if __name__ == "__main__":
    main()
