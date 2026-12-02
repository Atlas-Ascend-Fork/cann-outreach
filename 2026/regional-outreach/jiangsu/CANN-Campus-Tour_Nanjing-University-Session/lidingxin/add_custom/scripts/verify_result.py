#!/usr/bin/env python3
# 校验算子输出: 逐元素比对实际输出与 golden
# 用法: python3 verify_result.py <actual_z.bin> <golden.bin>

import numpy as np
import sys


def main():
    if len(sys.argv) < 3:
        print("usage: python3 verify_result.py <actual_z.bin> <golden.bin>")
        return 1

    actual = np.fromfile(sys.argv[1], dtype=np.float16)
    golden = np.fromfile(sys.argv[2], dtype=np.float16)

    if actual.size != golden.size:
        print(f"size mismatch: actual={actual.size}, golden={golden.size}")
        return 1

    if np.array_equal(actual, golden):
        print(f"verify success! total = {actual.size}")
        return 0

    diff = np.where(actual != golden)[0]
    for i in diff[:10]:
        print(f"mismatch at [{i}]: actual={actual[i]}, golden={golden[i]}")
    print(f"verify failed, {diff.size} mismatches")
    return 1


if __name__ == "__main__":
    sys.exit(main())
