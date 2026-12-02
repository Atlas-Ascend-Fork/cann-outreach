#!/usr/bin/env python3
# ==============================================================================
# 验证 add_custom 算子输出结果的正确性
# 用法: python3 verify_result.py [num1] [num2]
#   从当前目录读取 x.bin / y.bin / z.bin, 与 numpy 计算的 z = x + y 对比
# ==============================================================================

import sys
import numpy as np


def main():
    num1 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    num2 = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    shape = (num1, num2)

    x = np.fromfile("x.bin", dtype=np.float16)
    y = np.fromfile("y.bin", dtype=np.float16)
    z = np.fromfile("z.bin", dtype=np.float16)

    if x.size != y.size or x.size != z.size:
        print("[ERROR] size mismatch: x {}, y {}, z {}".format(x.size, y.size, z.size))
        return 1

    # float16 加法与 float32 计算的 golden 对比, 允许少量精度误差
    golden = x.astype(np.float32) + y.astype(np.float32)

    z_actual = z.astype(np.float32)
    max_diff = np.max(np.abs(golden - z_actual)) if golden.size else 0.0
    print("max diff = {}".format(max_diff))

    # float16 加法允许少量精度误差
    if max_diff < 0.01:
        print("test pass")
        return 0
    else:
        print("test failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
