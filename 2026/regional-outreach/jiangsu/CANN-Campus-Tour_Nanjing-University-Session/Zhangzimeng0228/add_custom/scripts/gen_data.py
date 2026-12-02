#!/usr/bin/env python3
# 生成 add_custom 算子的输入测试数据 x.bin / y.bin，并生成期望结果 golden.bin
import numpy as np
import os

SHAPE = (8, 16)  # 2维 [N1, N2]，可按需修改
DTYPE = np.float16
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    x = np.random.randn(*SHAPE).astype(DTYPE)
    y = np.random.randn(*SHAPE).astype(DTYPE)
    z = (x + y).astype(DTYPE)

    x.tofile(os.path.join(OUT_DIR, "x.bin"))
    y.tofile(os.path.join(OUT_DIR, "y.bin"))
    z.tofile(os.path.join(OUT_DIR, "golden.bin"))
    print(f"shape: {SHAPE}, dtype: {DTYPE}")
    print(f"生成文件: {OUT_DIR}/x.bin, y.bin, golden.bin")


if __name__ == "__main__":
    main()
