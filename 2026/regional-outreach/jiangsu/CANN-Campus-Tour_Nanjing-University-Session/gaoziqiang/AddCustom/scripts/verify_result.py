#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验算子输出 z 与 golden 结果的一致性"""
import numpy as np
import os
import sys

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if len(sys.argv) > 1:
        script_dir = sys.argv[1]

    x = np.fromfile(os.path.join(script_dir, "x_fp16.bin"), dtype=np.float16)
    y = np.fromfile(os.path.join(script_dir, "y_fp16.bin"), dtype=np.float16)
    z = np.fromfile(os.path.join(script_dir, "z_fp16.bin"), dtype=np.float16)
    golden = x + y

    if np.array_equal(z, golden):
        print("校验通过: 输出与 golden 一致")
        return 0
    diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
    print(f"校验失败: 最大误差 {diff.max():.6f}")
    return 1

if __name__ == "__main__":
    sys.exit(main())
