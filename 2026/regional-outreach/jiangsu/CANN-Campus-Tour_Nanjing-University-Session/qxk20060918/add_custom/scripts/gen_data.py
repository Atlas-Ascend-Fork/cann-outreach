#!/usr/bin/env python3
# 生成add_custom算子的测试数据
import numpy as np

N2, N1 = 4, 2048  # shape [N2, N1], 总元素8192可被32核整除

x = np.random.randn(N2 * N1).astype(np.float16)
y = np.random.randn(N2 * N1).astype(np.float16)
np.save("x.bin", x)
np.save("y.bin", y)
print("generated x.bin, y.bin, shape: [%d, %d], dtype: float16" % (N2, N1))
