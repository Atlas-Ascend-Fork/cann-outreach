#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 atanh 算子测试输入数据（float16，取值范围 (-0.9, 0.9)，保证落回 half 后仍在定义域内）。"""
import numpy as np

N4, N3, N2, N1 = 4, 3, 2, 2  # 默认 4 维 shape [4,3,2,2]，可按需修改

def main():
    rng = np.random.default_rng(42)
    # 生成 (-1, 1) 内的 float32，再取 half 再转回，保证定义域
    x = (rng.uniform(-0.9, 0.9, (N4, N3, N2, N1)).astype(np.float16)).astype(np.float32)
    x.astype(np.float16).tofile("x.bin")
    # 参考结果（float32 精度计算 atanh）
    y_ref = np.arctanh(x).astype(np.float16)
    y_ref.tofile("y_ref.bin")
    print(f"已生成 x.bin 与 y_ref.bin，shape = [{N4}, {N3}, {N2}, {N1}]，dtype = float16")

if __name__ == "__main__":
    main()
