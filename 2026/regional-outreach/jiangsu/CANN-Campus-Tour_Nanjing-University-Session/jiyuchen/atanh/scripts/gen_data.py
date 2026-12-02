#!/usr/bin/env python3
# scripts/gen_data.py : 生成输入数据 (float16, 值域 (-1,1))
import numpy as np
import os

TOTAL = 2 * 4 * 8 * 128  # [N4, N3, N2, N1] = [2, 4, 8, 128]

def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    x = np.random.uniform(-0.9, 0.9, TOTAL).astype(np.float16)
    x.tofile(os.path.join(out_dir, "input_x.bin"))
    print(f"生成完成: data/input_x.bin, {TOTAL} 个 float16 元素")

if __name__ == "__main__":
    main()
