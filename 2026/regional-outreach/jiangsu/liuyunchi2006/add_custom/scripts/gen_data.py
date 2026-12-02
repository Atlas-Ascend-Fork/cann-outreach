#!/usr/bin/env python3
# 生成测试输入 input_x.bin / input_y.bin（float16，形状 [4, 4096]）
import numpy as np
import os

N2, N1 = 4, 4096
os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

for name, value in (("input_x.bin", 1.0), ("input_y.bin", 2.0)):
    data = np.full((N2, N1), value, dtype=np.float16)
    data.tofile(os.path.join("input", name))
print("test data generated: shape [%d, %d], dtype float16" % (N2, N1))
