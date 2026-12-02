#!/usr/bin/env python3
# 校验算子输出 result.bin 与 numpy 金标准
import numpy as np
import sys

SHAPE = (16, 2048)

if __name__ == "__main__":
    x = np.fromfile("x.bin", dtype=np.float16)
    y = np.fromfile("y.bin", dtype=np.float16)
    z = np.fromfile("result.bin", dtype=np.float16)

    gold = (x + y).astype(np.float16)
    if z.size != gold.size:
        print(f"FAIL: size mismatch, got {z.size}, expect {gold.size}")
        sys.exit(1)

    if np.allclose(z, gold, rtol=1e-3, atol=1e-3):
        print("PASS: result matches golden data")
    else:
        diff = np.abs(z - gold).max()
        print(f"FAIL: max diff = {diff}")
        sys.exit(1)
