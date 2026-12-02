#!/usr/bin/env python3
# gen_data.py - 生成 add_custom 算子的测试输入数据
#
# 用法：python3 gen_data.py
# 生成：
#   test/data/input_x.bin   输入 x（float16, shape [4, 8]）
#   test/data/input_y.bin   输入 y（float16, shape [4, 8]）

import os
import numpy as np

N2, N1 = 4, 8
SHAPE = (N2, N1)
DTYPE = np.float16

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "test", "data")
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(42)
x = (rng.random(SHAPE) * 2 - 1).astype(DTYPE)   # [-1, 1)
y = (rng.random(SHAPE) * 2 - 1).astype(DTYPE)

x.tofile(os.path.join(OUT_DIR, "input_x.bin"))
y.tofile(os.path.join(OUT_DIR, "input_y.bin"))

# golden 数据（float32 精度累加参考）
z = (x.astype(np.float32) + y.astype(np.float32)).astype(DTYPE)
z.tofile(os.path.join(OUT_DIR, "golden_z.bin"))

print(f"generated test data in {OUT_DIR}:")
for f in ("input_x.bin", "input_y.bin", "golden_z.bin"):
    p = os.path.join(OUT_DIR, f)
    print(f"  {f}  {os.path.getsize(p)} bytes")
