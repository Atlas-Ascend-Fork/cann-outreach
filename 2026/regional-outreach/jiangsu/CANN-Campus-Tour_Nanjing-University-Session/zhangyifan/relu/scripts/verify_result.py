#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
校验 Relu 算子输出结果
用法: python verify_result.py [实际输出文件路径]
默认读取 output/output_y.bin，与 golden 值对比
"""
import numpy as np
import os
import sys

def verify():
    out_file = sys.argv[1] if len(sys.argv) > 1 else "output/output_y.bin"
    in_file = "input/input_x.bin"
    if not (os.path.exists(out_file) and os.path.exists(in_file)):
        print("错误: 找不到输入/输出文件，请先运行 gen_data_ver1c.py 并执行算子")
        return 1

    x = np.fromfile(in_file, dtype=np.float16)
    y = np.fromfile(out_file, dtype=np.float16)
    if x.shape != y.shape:
        print("错误: 输出元素数与输入不一致")
        return 1

    golden = np.maximum(x, np.zeros_like(x)).astype(np.float16)
    max_diff = np.max(np.abs(y.astype(np.float32) - golden.astype(np.float32)))
    print("最大误差: %f" % max_diff)
    if np.allclose(y, golden, rtol=1e-3, atol=1e-3):
        print("校验通过 ✓")
        return 0
    print("校验失败，结果不一致")
    return 1

if __name__ == "__main__":
    sys.exit(verify())
