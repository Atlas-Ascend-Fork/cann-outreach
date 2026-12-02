#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 atanh 算子输出。

读取 input_x.bin 与 output_y.bin（float16），与 numpy 计算的参考结果
arctanh(x) = 0.5 * ln((1+x)/(1-x)) 逐元素比对。

用法:
    python3 verify_result.py <input_x.bin> <output_y.bin>
"""
import sys

import numpy as np

SHAPE = [4, 3, 2, 1]


def main():
    if len(sys.argv) != 3:
        print("usage: python3 verify_result.py <input_x.bin> <output_y.bin>")
        return 1

    x = np.fromfile(sys.argv[1], dtype=np.float16)
    y = np.fromfile(sys.argv[2], dtype=np.float16)
    if x.size != y.size:
        print("FAIL: element count mismatch (%d vs %d)" % (x.size, y.size))
        return 1

    x32 = x.astype(np.float32)
    ref = 0.5 * np.log((1.0 + x32) / (1.0 - x32))
    got = y[: x.size].astype(np.float32)

    # float16 精度下允许 2e-2 的绝对/相对误差
    diff = np.abs(got - ref)
    ok = np.all(diff <= 2e-2 + 2e-2 * np.abs(ref))

    if ok:
        print("PASS: max abs diff = %.6f" % diff.max())
        return 0
    print("FAIL: max abs diff = %.6f" % diff.max())
    return 1


if __name__ == "__main__":
    sys.exit(main())
