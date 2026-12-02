#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare operator output z.bin against golden.bin for add_custom verification."""
import numpy as np
import sys
import os

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 verify_result.py <z.bin> <golden.bin>")
        return 1
    z_path, golden_path = sys.argv[1], sys.argv[2]
    if not (os.path.exists(z_path) and os.path.exists(golden_path)):
        print("ERROR: input file(s) not found:", z_path, golden_path)
        return 1

    z = np.fromfile(z_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)
    if z.size != golden.size:
        print("ERROR: size mismatch: z =", z.size, ", golden =", golden.size)
        return 1

    if np.allclose(z.astype(np.float32), golden.astype(np.float32), rtol=1e-3, atol=1e-3):
        print("PASS: result matches golden (max diff within tolerance)")
        return 0
    diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
    print("FAIL: max diff =", diff.max())
    return 1

if __name__ == "__main__":
    sys.exit(main())
