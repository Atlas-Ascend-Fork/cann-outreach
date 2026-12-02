#!/usr/bin/env python3
# 生成 add_custom 算子的测试输入数据 (float16, 二进制)
import numpy as np
import os

SHAPE = (64, 64)  # [N2, N1] 二维形状

def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    x = np.random.uniform(-10, 10, SHAPE).astype(np.float16)
    y = np.random.uniform(-10, 10, SHAPE).astype(np.float16)
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.tofile(os.path.join(out_dir, "input_x.bin"))
    y.tofile(os.path.join(out_dir, "input_y.bin"))
    golden.tofile(os.path.join(out_dir, "golden.bin"))
    print(f"INFO: generated test data in {out_dir}, shape={SHAPE}, dtype=float16")

if __name__ == "__main__":
    main()
