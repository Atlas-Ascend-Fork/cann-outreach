#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py —— 生成 AddCustom 算子验证用的输入数据与真值数据
用法：python3 scripts/gen_data.py
"""
import numpy as np
import os

N2, N1 = 4, 8  # 2 维输入 shape [N2, N1]
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    x = np.random.randn(N2, N1).astype(np.float16)
    y = np.random.randn(N2, N1).astype(np.float16)
    golden = (x + y).astype(np.float16)  # z = x + y 真值

    x.tofile(os.path.join(OUT_DIR, "x.bin"))
    y.tofile(os.path.join(OUT_DIR, "y.bin"))
    golden.tofile(os.path.join(OUT_DIR, "golden.bin"))
    print(f"[INFO] 已生成 shape=({N2}, {N1}) float16 数据至 {OUT_DIR}")


if __name__ == "__main__":
    main()
