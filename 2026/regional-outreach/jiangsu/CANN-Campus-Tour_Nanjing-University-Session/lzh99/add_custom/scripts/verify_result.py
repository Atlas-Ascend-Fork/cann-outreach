#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 算子输出 z 与 numpy 参考结果是否一致。

用法：python3 verify_result.py [z.bin路径，默认 z.bin]
"""
import sys
import numpy as np

Z_PATH = sys.argv[1] if len(sys.argv) > 1 else "z.bin"

if __name__ == "__main__":
    x = np.fromfile("x.bin", dtype=np.float16)
    y = np.fromfile("y.bin", dtype=np.float16)
    z = np.fromfile(Z_PATH, dtype=np.float16)
    if z.size != x.size:
        print(f"[ERROR] z.bin size {z.size} != x.bin size {x.size}")
        sys.exit(1)
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    max_err = np.max(np.abs(z.astype(np.float32) - golden.astype(np.float32)))
    if np.allclose(z, golden, rtol=1e-3, atol=1e-3):
        print(f"[PASS] add_custom result correct, max abs error = {max_err}")
        sys.exit(0)
    print(f"[FAIL] mismatch, max abs error = {max_err}")
    sys.exit(1)
