#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
校验 add_custom 算子输出结果 z 与期望值 z = x + y 是否一致。
用法: python3 verify_result.py
读取当前目录下 x.bin / y.bin / z.bin（float16）。
"""
import numpy as np

def main():
    x = np.fromfile("x.bin", dtype=np.float16)
    y = np.fromfile("y.bin", dtype=np.float16)
    z = np.fromfile("z.bin", dtype=np.float16)

    if not (len(x) == len(y) == len(z)):
        print("ERROR: x/y/z 元素数量不一致: %d, %d, %d" % (len(x), len(y), len(z)))
        return 1

    golden = (x + y).astype(np.float16)
    max_diff = np.max(np.abs(golden.astype(np.float32) - z.astype(np.float32)))

    if np.allclose(z, golden, rtol=1e-3, atol=1e-3):
        print("PASS: max diff = %f" % max_diff)
        return 0
    else:
        print("FAIL: max diff = %f" % max_diff)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
