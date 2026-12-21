#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子结果比对脚本

将算子在 NPU 上产出的 z（.bin）与 CPU 参考结果 z_ref.bin 逐元素比对，
校验公式 z = x + y 的精度是否达标（fp16 逐元素加法，允许 1 ulp 级别误差）。

用法：
  python3 scripts/verify_result.py [--z result.bin] [--ref z_ref.bin]
    [--atol 0.0] [--rtol 1e-3]
"""
import argparse
import json
import os
import sys

import numpy as np


def verify(z_path, ref_path, atol, rtol):
    z = np.fromfile(z_path, dtype=np.float16)
    ref = np.fromfile(ref_path, dtype=np.float16)
    if z.shape != ref.shape:
        print("FAIL: shape mismatch: result %s vs ref %s" % (z.shape, ref.shape))
        return 1

    diff = np.abs(z.astype(np.float32) - ref.astype(np.float32))
    tol = atol + rtol * np.abs(ref.astype(np.float32))
    bad_mask = diff > tol
    bad_count = int(np.count_nonzero(bad_mask))

    print("compared %d elements, max_abs_diff=%.6g, mismatch=%d" % (z.size, float(diff.max()), bad_count))
    if bad_count == 0:
        print("PASS: add_custom result matches reference (z = x + y)")
        return 0
    idx = np.flatnonzero(bad_mask)[:8]
    for i in idx:
        print("  mismatch at index %d: result=%g ref=%g" % (i, float(z[i]), float(ref[i]))
    print("FAIL: add_custom result differs from reference")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="add_custom result verifier")
    parser.add_argument("--z", default="output/z.bin", help="NPU output tensor bin")
    parser.add_argument("--ref", default="output/z_ref.bin", help="CPU reference bin")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args()
    sys.exit(verify(args.z, args.ref, args.atol, args.rtol))
