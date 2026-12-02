#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 算子输出 z.bin 与参考结果 golden.bin 的一致性。

用法:
    python3 verify_result.py [z.bin 路径] [golden.bin 路径]
"""
import sys
import numpy as np


def main():
    z_path = sys.argv[1] if len(sys.argv) > 1 else "z.bin"
    golden_path = sys.argv[2] if len(sys.argv) > 2 else "golden.bin"

    z = np.load(z_path)
    golden = np.load(golden_path)

    if z.shape != golden.shape:
        print(f"[FAIL] shape mismatch: z{z.shape} vs golden{golden.shape}")
        sys.exit(1)

    max_diff = np.max(np.abs(z.astype(np.float32) - golden.astype(np.float32)))
    if max_diff < 1e-3:
        print(f"[PASS] max_diff={max_diff:.6f} < 1e-3")
    else:
        print(f"[FAIL] max_diff={max_diff:.6f} >= 1e-3")
        sys.exit(2)


if __name__ == "__main__":
    main()
