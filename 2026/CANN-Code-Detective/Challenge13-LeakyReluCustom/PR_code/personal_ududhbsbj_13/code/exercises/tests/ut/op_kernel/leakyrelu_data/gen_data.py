#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成含负半轴的非平凡输入与 golden（LeakyReLU UT 辅助数据）"""
import numpy as np
import os

def impl(x, a=0.01):
    d = x.dtype
    x64 = x.astype(np.float64)
    return (np.maximum(x64, 0.0) + a * np.minimum(x64, 0.0)).astype(d)

if __name__ == "__main__":
    pat = np.array([3.0, -3.0, 0.0, -0.0, 1e-4, -1e4, 10.0, -10.0], dtype=np.float32)
    x = np.tile(pat, 16384 // 8).astype(np.float32)
    g = impl(x, 0.01)
    x.tofile("float32_input_leakyrelu_x.bin")
    g.tofile("float32_golden_leakyrelu.bin")
    print("generated", x.size, "elements")
