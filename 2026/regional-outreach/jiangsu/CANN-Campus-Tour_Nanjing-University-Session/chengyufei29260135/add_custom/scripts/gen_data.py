#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子测试数据: x.bin / y.bin (float16, shape [8, 4096])"""
import numpy as np
import os

N2, N1 = 8, 4096
out_dir = os.path.dirname(os.path.abspath(__file__))

x = np.random.uniform(-10, 10, size=(N2, N1)).astype(np.float16)
y = np.random.uniform(-10, 10, size=(N2, N1)).astype(np.float16)
z = (x + y).astype(np.float16)

x.astype(np.float16).tofile(os.path.join(out_dir, "x.bin"))
y.astype(np.float16).tofile(os.path.join(out_dir, "y.bin"))
z.tofile(os.path.join(out_dir, "z_golden.bin"))
print("gen data done: x.bin y.bin z_golden.bin shape=(%d, %d) dtype=float16" % (N2, N1))
