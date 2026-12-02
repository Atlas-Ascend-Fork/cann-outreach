#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py
生成 add_custom 算子的输入测试数据（x、y）与 golden 期望结果（golden），
保存为 .bin 文件，供 run_add_custom.py 和 verify_result.py 使用。
"""

import numpy as np
import os

SHAPE = (2, 8)  # 2 维 ND 张量 [N2, N1]，可按需修改
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def gen_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    x = np.random.uniform(-10, 10, SHAPE).astype(np.float16)
    y = np.random.uniform(-10, 10, SHAPE).astype(np.float16)
    golden = x + y  # float16 逐元素相加

    x.tofile(os.path.join(DATA_DIR, "x.bin"))
    y.tofile(os.path.join(DATA_DIR, "y.bin"))
    golden.tofile(os.path.join(DATA_DIR, "golden.bin"))
    print(f"数据已生成至 {DATA_DIR}: x.bin, y.bin, golden.bin, shape={SHAPE}, dtype=float16")


if __name__ == "__main__":
    gen_data()
