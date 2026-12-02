#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
精度验证脚本 —— 将算子实际输出与 numpy 参考结果比对

用法：
  python3 verify_result.py <actual_out.bin> [expected_out.bin]
  expected 缺省为 build/data/expected_out.bin

GCD 的输出为整数值（float16），预期逐元素严格相等。
输出总元素数、不一致个数、最大绝对误差与首个不一致位置；
一致时退出码 0，否则 1。
"""
import os
import sys

import numpy as np


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    here = os.path.dirname(os.path.abspath(__file__))
    default_exp = os.path.normpath(os.path.join(here, "..", "build", "data", "expected_out.bin"))
    actual_path = sys.argv[1]
    expected_path = sys.argv[2] if len(sys.argv) > 2 else default_exp

    actual = np.fromfile(actual_path, dtype=np.float16).astype(np.float64)
    expected = np.fromfile(expected_path, dtype=np.float16).astype(np.float64)
    if actual.size != expected.size:
        print(f"[FAIL] 元素数不一致: actual={actual.size}, expected={expected.size}")
        return 1

    diff = np.abs(actual - expected)
    bad = np.nonzero(diff != 0)[0]
    if bad.size == 0:
        print(f"[PASS] {actual.size} 个元素全部一致")
        return 0
    i = int(bad[0])
    print(f"[FAIL] {bad.size}/{actual.size} 个元素不一致，最大绝对误差 {float(diff.max())}")
    print(f"  首个不一致: index={i}, actual={actual[i]}, expected={expected[i]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
