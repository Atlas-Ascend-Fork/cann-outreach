#!/usr/bin/env python3
# 校验算子输出与 golden 结果的一致性
# 用法: python3 verify_result.py [输出文件] [golden文件] [元素总数]
import numpy as np
import sys

def main():
    z_path = sys.argv[1] if len(sys.argv) > 1 else "./data/z.bin"
    golden_path = sys.argv[2] if len(sys.argv) > 2 else "./data/golden_z.bin"
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 8 * 128

    z = np.fromfile(z_path, dtype=np.float16, count=count)
    golden = np.fromfile(golden_path, dtype=np.float16, count=count)

    if z.shape != golden.shape:
        print("[verify] FAIL: shape mismatch")
        sys.exit(1)

    if np.allclose(z, golden, rtol=1e-3, atol=1e-3, equal_nan=False):
        print("[verify] PASS: result matches golden")
    else:
        diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
        print(f"[verify] FAIL: max diff = {diff.max()}")
        sys.exit(1)

if __name__ == "__main__":
    main()
