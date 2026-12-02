#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子测试数据生成脚本
生成二维 float16 张量 x、y 的二进制文件，并计算期望结果 golden.bin。

用法：python3 gen_data.py [N2] [N1]
输出：x.bin / y.bin / golden.bin
"""
import numpy as np
import os

def main():
    n2, n1 = 8, 2048  # 默认 Shape [N2, N1]
    if len(os.sys.argv) >= 3:
        n2, n1 = int(os.sys.argv[1]), int(os.sys.argv[2])

    shape = (n2, n1)
    np.random.seed(42)

    x = np.random.uniform(-1, 1, shape).astype(np.float16)
    y = np.random.uniform(-1, 1, shape).astype(np.float16)
    golden = (x + y).astype(np.float16)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    x.tofile(os.path.join(out_dir, "x.bin"))
    y.tofile(os.path.join(out_dir, "y.bin"))
    golden.tofile(os.path.join(out_dir, "golden.bin"))

    print(f"[INFO] shape: [{n2}, {n1}], dtype: float16")
    print(f"[INFO] files written to: {out_dir}")
    print(f"       x.bin ({x.size * 2} bytes)")
    print(f"       y.bin ({y.size * 2} bytes)")
    print(f"       golden.bin ({golden.size * 2} bytes)")

if __name__ == "__main__":
    main()
