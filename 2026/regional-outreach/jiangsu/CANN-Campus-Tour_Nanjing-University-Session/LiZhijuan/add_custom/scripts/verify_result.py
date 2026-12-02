#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py —— 比对算子输出与真值数据是否一致
用法：python3 scripts/verify_result.py
"""
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def main():
    golden = np.fromfile(os.path.join(DATA_DIR, "golden.bin"), dtype=np.float16)
    output = np.fromfile(os.path.join(DATA_DIR, "output.bin"), dtype=np.float16)

    if golden.shape != output.shape:
        print("[ERROR] 输出与真值 shape 不一致：%s vs %s" % (output.shape, golden.shape))
        return 1

    if np.allclose(output, golden, rtol=1e-3, atol=1e-3):
        print("[PASS] 算子输出与真值一致")
        return 0
    print("[FAIL] 算子输出与真值不一致")
    print("golden:", golden[:10])
    print("output:", output[:10])
    return 1


if __name__ == "__main__":
    exit(main())
