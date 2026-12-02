#!/usr/bin/env python3
"""生成 atanh 算子测试数据: x_data.bin (float16 二进制, 4 维 [N4,N3,N2,N1])"""
import numpy as np

# 4 维 shape [N4,N3,N2,N1]
N4, N3, N2, N1 = 4, 8, 64, 128

total = N4 * N3 * N2 * N1
# atanh 定义域 |x| < 1，生成 (-0.98, 0.98) 区间数据
x = (np.random.rand(total) * 1.96 - 0.98).astype(np.float16)

with open("x_data.bin", "wb") as f:
    f.write(x.tobytes())

# numpy 基准结果，供 verify_result.py 校验
expect = np.arctanh(x.astype(np.float32)).astype(np.float16)
with open("expect_data.bin", "wb") as f:
    f.write(expect.tobytes())

print(f"生成 x_data.bin / expect_data.bin: shape=[{N4},{N3},{N2},{N1}], 元素数={total}")
