#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对比 add_custom 算子输出与标杆结果：
  python3 verify_result.py <z.bin> [golden.bin]
  默认 z.bin 对比 golden.bin，容差内一致则打印 PASS，否则 FAIL。
"""
import sys
import numpy as np

def main():
    if len(sys.argv) < 2:
        print("usage: python3 verify_result.py <z.bin> [golden.bin]")
        sys.exit(1)

    z_file = sys.argv[1]
    golden_file = sys.argv[2] if len(sys.argv) > 2 else "golden.bin"

    z = np.fromfile(z_file, dtype=np.float16)
    golden = np.fromfile(golden_file, dtype=np.float16)

    if z.size != golden.size:
        print("FAIL: size mismatch, z =", z.size, "golden =", golden.size)
        sys.exit(1)

    diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
    max_diff = float(diff.max())
    rel_ok = bool(np.all(diff <= np.maximum(np.abs(golden.astype(np.float32)) * 1e-3, 1e-3)))

    if rel_ok:
        print("PASS: max_diff =", max_diff)
    else:
        print("FAIL: max_diff =", max_diff)
        sys.exit(1)

if __name__ == "__main__":
    main()
