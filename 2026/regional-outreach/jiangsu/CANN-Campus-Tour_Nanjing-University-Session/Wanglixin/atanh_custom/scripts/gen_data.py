#!/usr/bin/env python3
# 生成 atanh 测试输入数据：data/x.bin（float16, [N4, N3, N2, N1]）
import os
import numpy as np

N4, N3, N2, N1 = 2, 3, 4, 16

def main():
    os.makedirs("data", exist_ok=True)
    # atanh 定义域为 (-1, 1)，避开边界
    x = (np.random.randn(N4, N3, N2, N1) * 0.4).astype(np.float16)
    np.clip(x, -0.99, 0.99, out=x)
    x.tofile(os.path.join("data", "x.bin"))
    print(f"已生成 data/x.bin: shape=({N4}, {N3}, {N2}, {N1}), dtype=float16")

if __name__ == "__main__":
    main()
