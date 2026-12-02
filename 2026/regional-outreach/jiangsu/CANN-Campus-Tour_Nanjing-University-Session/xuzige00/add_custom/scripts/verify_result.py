#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py
校验 add_custom 算子输出 z 与 golden 结果是否一致。

用法:
    python3 verify_result.py <z.bin> [golden.bin] [rtol] [atol]
默认 golden 路径为 ./data/golden.bin，容差默认 rtol=1e-3, atol=1e-3 (float16)。
退出码: 0 表示校验通过, 1 表示校验失败或出错。
"""
import sys
import os
import numpy as np


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 verify_result.py <z.bin> [golden.bin] [rtol] [atol]")
        return 1

    z_path = sys.argv[1]
    golden_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join("data", "golden.bin")
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
    atol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3

    if not os.path.exists(z_path):
        print(f"[verify] ERROR: result file not found: {z_path}")
        return 1
    if not os.path.exists(golden_path):
        print(f"[verify] ERROR: golden file not found: {golden_path}")
        return 1

    z = np.fromfile(z_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)

    if z.shape != golden.shape:
        print(f"[verify] ERROR: size mismatch, z={z.shape}, golden={golden.shape}")
        return 1

    if np.allclose(z, golden, rtol=rtol, atol=atol):
        print("[verify] PASS: z matches golden.")
        return 0

    diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
    max_diff = diff.max()
    print(f"[verify] FAIL: mismatch detected, max_diff={max_diff}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
