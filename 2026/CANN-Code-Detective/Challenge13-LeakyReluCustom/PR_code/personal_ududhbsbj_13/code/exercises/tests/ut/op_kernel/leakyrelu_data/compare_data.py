#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐元素比对 kernel UT 输出与 golden（含负半轴、零、边界）"""
import sys
import numpy as np

def main():
    out = np.fromfile(sys.argv[1], dtype=np.float32)
    golden = np.fromfile(sys.argv[2], dtype=np.float32)
    if out.size != golden.size:
        print("size mismatch", out.size, golden.size); return 1
    diff = np.abs(out.astype(np.float64) - golden.astype(np.float64))
    bad = int(np.count_nonzero(diff > 1e-3))
    print("mismatched=%d/%d max_abs=%.6g" % (bad, out.size, float(diff.max())))
    return 0 if bad == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
