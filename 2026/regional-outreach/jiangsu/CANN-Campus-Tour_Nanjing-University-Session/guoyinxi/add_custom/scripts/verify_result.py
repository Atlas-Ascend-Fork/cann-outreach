#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
校验 add_custom 算子实际输出与期望结果（golden_z.bin）是否一致。
用法: python3 verify_result.py <output_z.bin> <golden_z.bin> [rtol] [atol]
"""
import sys
import numpy as np


def main():
    if len(sys.argv) < 3:
        print("usage: python3 verify_result.py <output_z.bin> <golden_z.bin> [rtol] [atol]")
        sys.exit(1)
    output_path = sys.argv[1]
    golden_path = sys.argv[2]
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
    atol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3

    output = np.fromfile(output_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)
    if output.size != golden.size:
        print("FAIL: size mismatch, output=%d, golden=%d" % (output.size, golden.size))
        sys.exit(1)

    diff = np.abs(output.astype(np.float32) - golden.astype(np.float32))
    ok = np.allclose(output.astype(np.float32), golden.astype(np.float32), rtol=rtol, atol=atol)
    if ok:
        print("PASS: output matches golden (max diff %.6g, %d elements)" % (diff.max(), output.size))
    else:
        print("FAIL: max diff %.6g, %d/%d elements exceed tolerance"
              % (diff.max(), int((diff > (atol + rtol * np.abs(golden.astype(np.float32)))).sum()), output.size))
        sys.exit(1)


if __name__ == "__main__":
    main()
