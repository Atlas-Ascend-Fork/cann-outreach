#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子结果验证脚本
用法：python3 verify_result.py <input_x.bin> <input_y.bin> <output_z.bin>
逐元素比较算子输出 output_z.bin 与 numpy 期望结果 z = x + y，
输出 PASS / FAIL。
"""
import sys
import numpy as np

RTOL = 1e-3
ATOL = 1e-3


def main():
    if len(sys.argv) != 4:
        print("usage: python3 verify_result.py <input_x.bin> <input_y.bin> <output_z.bin>")
        return 1

    x = np.fromfile(sys.argv[1], dtype=np.float16)
    y = np.fromfile(sys.argv[2], dtype=np.float16)
    z = np.fromfile(sys.argv[3], dtype=np.float16)

    if not (x.size == y.size == z.size):
        print("FAIL: element count mismatch, x=%d y=%d z=%d" % (x.size, y.size, z.size))
        return 1

    golden = x.astype(np.float32) + y.astype(np.float32)
    actual = z.astype(np.float32)
    ok = np.allclose(actual, golden, rtol=RTOL, atol=ATOL)

    if ok:
        print("PASS: add_custom result matches golden data.")
        return 0
    else:
        diff = np.abs(actual - golden)
        print("FAIL: max diff = %.6f at index %d" % (diff.max(), int(diff.argmax())))
        return 1


if __name__ == "__main__":
    sys.exit(main())
