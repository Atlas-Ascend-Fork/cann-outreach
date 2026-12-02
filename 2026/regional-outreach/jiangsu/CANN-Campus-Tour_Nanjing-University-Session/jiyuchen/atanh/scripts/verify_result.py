#!/usr/bin/env python3
# scripts/verify_result.py : 将算子输出与 numpy 参考值比对
import numpy as np
import os
import sys

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
EPS = 1e-3

def main():
    x = np.fromfile(os.path.join(DATA_DIR, "input_x.bin"), dtype=np.float16)
    z = np.fromfile(os.path.join(DATA_DIR, "output_z.bin"), dtype=np.float16)
    if x.size != z.size:
        print(f"[FAIL] 元素数不一致: x={x.size}, z={z.size}")
        return 1
    expect = np.arctanh(x.astype(np.float32)).astype(np.float16)
    diff = np.abs(z.astype(np.float32) - expect.astype(np.float32))
    if diff.max() <= EPS:
        print(f"[PASS] atanh result verified. max diff = {diff.max()}")
        return 0
    idx = int(np.argmax(diff))
    print(f"[FAIL] max diff = {diff.max()} at {idx}: got {z[idx]}, expect {expect[idx]}")
    return 1

if __name__ == "__main__":
    sys.exit(main())
