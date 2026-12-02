#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 算子输出 z 与 golden 结果的一致性"""
import numpy as np
import sys
import os

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    z_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(script_dir, "z_out.bin")
    golden_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(script_dir, "golden.bin")

    if not (os.path.exists(z_path) and os.path.exists(golden_path)):
        print(f"ERROR: missing file: {z_path} or {golden_path}")
        sys.exit(1)

    z = np.fromfile(z_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)

    if z.shape != golden.shape:
        print(f"ERROR: shape mismatch: z {z.shape} vs golden {golden.shape}")
        sys.exit(1)

    max_diff = np.max(np.abs(z.astype(np.float32) - golden.astype(np.float32)))
    print(f"max diff = {max_diff}")
    if max_diff < 1e-5:
        print("PASS")
    else:
        print("FAILED")
        sys.exit(1)

if __name__ == "__main__":
    main()
