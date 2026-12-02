#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比对 add_custom 算子输出与 numpy golden 数据。

用法: python3 verify_result.py <实际输出.npy> [golden目录]
默认 golden 目录为本脚本所在目录（gen_data.py 生成的位置）。
"""
import os
import sys

import numpy as np


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 verify_result.py <actual_output.npy> [golden_dir]")
        sys.exit(1)

    actual_path = sys.argv[1]
    golden_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))

    x = np.load(os.path.join(golden_dir, "input_x.npy"))
    y = np.load(os.path.join(golden_dir, "input_y.npy"))
    golden = np.load(os.path.join(golden_dir, "golden_z.npy"))
    actual = np.load(actual_path)

    if actual.shape != golden.shape:
        print(f"[FAIL] shape mismatch: actual={actual.shape}, golden={golden.shape}")
        sys.exit(1)

    max_diff = np.max(np.abs(actual.astype(np.float32) - golden.astype(np.float32)))
    if np.array_equal(actual, golden) or max_diff < 1e-2:
        print(f"[PASS] z = x + y verified. shape={x.shape}, max_diff={max_diff:.6f}")
        sys.exit(0)
    else:
        print(f"[FAIL] result mismatch. max_diff={max_diff}")
        sys.exit(1)


if __name__ == "__main__":
    main()
