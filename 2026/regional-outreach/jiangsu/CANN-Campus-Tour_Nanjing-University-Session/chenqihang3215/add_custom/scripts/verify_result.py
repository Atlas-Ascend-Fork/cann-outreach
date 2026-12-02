#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 的实际输出与期望输出的差异。

用法：
    python3 verify_result.py <actual_z.bin> <expected_z.bin> [rtol]

默认容差 rtol=1e-2（float16 精度），实际值与期望值逐元素比较。
"""
import sys
import numpy as np


def main():
    if len(sys.argv) < 3:
        print("usage: python3 verify_result.py <actual_z.bin> <expected_z.bin> [rtol]")
        sys.exit(2)

    actual_path = sys.argv[1]
    expected_path = sys.argv[2]
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-2

    actual = np.fromfile(actual_path, dtype=np.float16)
    expected = np.fromfile(expected_path, dtype=np.float16)

    if actual.size != expected.size:
        print("[FAIL] size mismatch: actual=%d, expected=%d" % (actual.size, expected.size))
        sys.exit(1)

    ok = np.allclose(actual, expected, rtol=rtol, atol=1e-3, equal_nan=False)
    max_diff = float(np.max(np.abs(actual.astype(np.float32) - expected.astype(np.float32))))

    if ok:
        print("[PASS] all elements match (rtol=%g), max_diff=%.6f" % (rtol, max_diff))
    else:
        print("[FAIL] elements differ, max_diff=%.6f" % max_diff)
        sys.exit(1)


if __name__ == "__main__":
    main()
