#!/usr/bin/env python3
# verify atanh2 operator accuracy: compare result npy against golden npy
import sys
import numpy as np

def main():
    if len(sys.argv) != 3:
        print("usage: python3 verify_result.py <result.npy> <golden.npy>")
        return 1
    result = np.load(sys.argv[1])
    golden = np.load(sys.argv[2])
    if result.shape != golden.shape:
        print(f"FAIL: shape mismatch {result.shape} vs {golden.shape}")
        return 1
    if np.allclose(result.astype(np.float32), golden.astype(np.float32), rtol=1e-2, atol=1e-2):
        print(f"PASS: {result.size} elements verified")
        return 0
    diff = np.abs(result.astype(np.float32) - golden.astype(np.float32))
    print(f"FAIL: max diff {diff.max():.6f}")
    return 1

if __name__ == "__main__":
    sys.exit(main())
