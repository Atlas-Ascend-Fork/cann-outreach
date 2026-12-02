#!/usr/bin/env python3
# 生成测试输入 x.bin / y.bin（float16，shape [16, 2048]）
import numpy as np

SHAPE = (16, 2048)  # 二维 [N2, N1]

if __name__ == "__main__":
    x = np.random.uniform(-10, 10, SHAPE).astype(np.float16)
    y = np.random.uniform(-10, 10, SHAPE).astype(np.float16)
    x.tofile("x.bin")
    y.tofile("y.bin")
    print("gen_data done: shape =", SHAPE, "dtype = float16")
