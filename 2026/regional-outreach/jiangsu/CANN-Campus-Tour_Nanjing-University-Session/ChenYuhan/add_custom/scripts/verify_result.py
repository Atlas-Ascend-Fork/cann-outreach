#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对比 add_custom 算子实际输出 output_0.bin 与期望结果 golden.bin 的精度。
用法：python3 verify_result.py [输出目录，默认 ../data]
"""
import numpy as np
import os
import sys

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUTPUT_FILE = os.path.join(DATA_DIR, "output_0.bin")
GOLDEN_FILE = os.path.join(DATA_DIR, "golden.bin")

# float16相对误差容限
REL_ERR_TOL = 1e-3


def main():
    if not (os.path.exists(OUTPUT_FILE) and os.path.exists(GOLDEN_FILE)):
        print(f"ERROR: missing {OUTPUT_FILE} or {GOLDEN_FILE}")
        return 1

    output = np.fromfile(OUTPUT_FILE, dtype=np.float16).astype(np.float32)
    golden = np.fromfile(GOLDEN_FILE, dtype=np.float32)

    if output.size != golden.size:
        print(f"ERROR: size mismatch, output={output.size}, golden={golden.size}")
        return 1

    rel_err = np.abs(output - golden) / (np.abs(golden) + 1e-6)
    max_err = rel_err.max()
    if max_err > REL_ERR_TOL:
        bad = int((rel_err > REL_ERR_TOL).sum())
        print(f"FAILED: {bad} elements exceed tolerance, max relative error = {max_err}")
        return 1

    print(f"Test PASSED: max relative error = {max_err:.6f} <= {REL_ERR_TOL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
