#!/usr/bin/env python3
# 生成 add_custom 算子的输入数据与金片（golden）结果
# 用法: python3 gen_data.py [N2] [N1] [输出目录]
import numpy as np
import os
import sys

def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "./data"

    os.makedirs(out_dir, exist_ok=True)
    x = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    y = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    z = (x + y).astype(np.float16)  # golden

    x.tofile(os.path.join(out_dir, "x.bin"))
    y.tofile(os.path.join(out_dir, "y.bin"))
    z.tofile(os.path.join(out_dir, "golden_z.bin"))
    print(f"[gen_data] shape=({n2},{n1}), files written to {out_dir}")

if __name__ == "__main__":
    main()
