#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 算子输出 z.bin 与期望结果 x.bin + y.bin 是否一致"""

import numpy as np
import sys

GOLDEN_TOLERANCE = 1e-2  # float16 精度容差


def verify(shape, input_dir="input", output_dir="output"):
    x = np.fromfile(f"{input_dir}/x.bin", dtype=np.float16)
    y = np.fromfile(f"{input_dir}/y.bin", dtype=np.float16)
    z = np.fromfile(f"{output_dir}/z.bin", dtype=np.float16)

    if z.size != x.size or z.size != y.size:
        print(f"[ERROR] size mismatch: x={x.size}, y={y.size}, z={z.size}")
        return False

    x = x.reshape(shape)
    y = y.reshape(shape)
    z = z.reshape(shape)
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
    if np.all(diff < GOLDEN_TOLERANCE):
        print("[SUCCESS] verify result: PASS")
        return True

    print(f"[ERROR] verify result: FAIL, max diff = {diff.max()}")
    return False


if __name__ == "__main__":
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    input_dir = sys.argv[3] if len(sys.argv) > 3 else "input"
    output_dir = sys.argv[4] if len(sys.argv) > 4 else "output"
    ok = verify((n2, n1), input_dir, output_dir)
    sys.exit(0 if ok else 1)
