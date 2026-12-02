#!/usr/bin/env python3
# 验证脚本：将算子输出 z.bin 与参考结果 x.bin + y.bin 比对
import os
import sys
import numpy as np


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    x = np.fromfile(os.path.join(script_dir, "x.bin"), dtype=np.float16)
    y = np.fromfile(os.path.join(script_dir, "y.bin"), dtype=np.float16)
    z_path = os.path.join(script_dir, "z.bin")
    if not os.path.exists(z_path):
        print("z.bin not found, please run the operator first.")
        sys.exit(1)
    z = np.fromfile(z_path, dtype=np.float16)

    if x.shape != z.shape or y.shape != z.shape:
        print("Shape mismatch between x/y/z.")
        sys.exit(1)

    ref = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    if np.array_equal(ref, z):
        print("PASS: z == x + y")
    else:
        diff = np.abs(ref.astype(np.float32) - z.astype(np.float32))
        print(f"FAIL: max diff = {diff.max()}")
        sys.exit(1)


if __name__ == "__main__":
    main()
