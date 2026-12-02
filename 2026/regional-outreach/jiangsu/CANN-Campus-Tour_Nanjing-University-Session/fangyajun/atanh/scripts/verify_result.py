#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 atanh 算子输出结果。

将算子输出与 numpy 参考值逐元素比较，全部误差小于阈值即通过。

用法:
    python3 verify_result.py <算子输出.bin> [输入数据.bin] [阈值默认 1e-3]
"""
import sys

import numpy as np


def main():
    if len(sys.argv) < 2:
        print("usage: python3 verify_result.py <output_y.bin> [input_x.bin] [rtol]")
        return 1

    y_path = sys.argv[1]
    x_path = sys.argv[2] if len(sys.argv) > 2 else "./data/input_x.bin"
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3

    x = np.fromfile(x_path, dtype=np.float16)
    y = np.fromfile(y_path, dtype=np.float16)

    if y.size != x.size:
        print("[FAIL] output size %d != input size %d" % (y.size, x.size))
        return 1

    ref = (0.5 * np.log((1.0 + x.astype(np.float32)) /
                        (1.0 - x.astype(np.float32)))).astype(np.float16)

    diff = np.abs(y.astype(np.float32) - ref.astype(np.float32))
    max_diff = diff.max() if diff.size else 0.0
    ok = bool((diff <= rtol * (np.abs(ref.astype(np.float32)) + 1.0)).all())

    print("elements   : %d" % y.size)
    print("max diff   : %.6f" % max_diff)
    print("tolerance  : %.6f (relative)" % rtol)
    print("[PASS] result matches reference" if ok else "[FAIL] result mismatch")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
