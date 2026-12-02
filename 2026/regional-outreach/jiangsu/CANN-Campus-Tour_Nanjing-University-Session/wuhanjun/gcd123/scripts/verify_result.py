#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_result.py — 校验 gcd123 算子输出与期望结果是否一致。

用法:
    python3 verify_result.py <实际输出.npy> [期望结果.npy]
期望结果默认取 scripts/data/expect_out.npy。
"""

import os
import sys
import numpy as np

DEFAULT_EXPECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "expect_out.npy")


def main():
    if len(sys.argv) < 2:
        print("用法: python3 verify_result.py <实际输出.npy> [期望结果.npy]")
        return 1

    actual_path = sys.argv[1]
    expect_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_EXPECT

    actual = np.load(actual_path)
    expect = np.load(expect_path)

    if actual.shape != expect.shape:
        print("[FAIL] Shape 不一致: actual={} expect={}".format(actual.shape, expect.shape))
        return 1

    if np.array_equal(np.nan_to_num(actual), np.nan_to_num(expect)):
        print("[PASS] gcd123 输出与期望结果一致, shape =", actual.shape)
        return 0

    print("[FAIL] 输出与期望结果不一致")
    print("  actual max abs diff =", np.max(np.abs(actual.astype(np.float32) - expect.astype(np.float32))))
    return 1


if __name__ == "__main__":
    sys.exit(main())
