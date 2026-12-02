#!/usr/bin/env python3
# 校验 add_custom 算子输出 z.bin 与本地 numpy 计算的期望结果
# 用法：python3 verify_result.py [N2] [N1]

import numpy as np
import sys


def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 128

    x = np.fromfile("x.bin", dtype=np.float16)
    y = np.fromfile("y.bin", dtype=np.float16)
    z = np.fromfile("z.bin", dtype=np.float16)

    if z.size != x.size or z.size != y.size:
        print("ERROR: data size mismatch, x={}, y={}, z={}".format(x.size, y.size, z.size))
        sys.exit(1)

    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    max_diff = np.max(np.abs(golden - z))
    if max_diff > 1e-3:
        print("ERROR: max diff {} exceeds threshold".format(max_diff))
        sys.exit(1)
    print("PASS: max diff = {}".format(max_diff))


if __name__ == "__main__":
    main()
