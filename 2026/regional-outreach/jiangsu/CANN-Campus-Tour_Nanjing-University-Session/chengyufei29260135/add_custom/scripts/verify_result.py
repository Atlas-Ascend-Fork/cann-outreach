#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比 add_custom 输出结果 z_result.bin 与期望值 z_golden.bin"""
import numpy as np
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
result_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(script_dir, "z_result.bin")
golden_path = os.path.join(script_dir, "z_golden.bin")

if not (os.path.exists(result_path) and os.path.exists(golden_path)):
    print("缺少结果文件或期望值文件")
    sys.exit(1)

z_result = np.fromfile(result_path, dtype=np.float16)
z_golden = np.fromfile(golden_path, dtype=np.float16)

if z_result.shape != z_golden.shape:
    print("shape 不一致: result=%s golden=%s" % (z_result.shape, z_golden.shape))
    sys.exit(1)

diff = np.abs(z_result.astype(np.float32) - z_golden.astype(np.float32))
max_diff = diff.max()
rel_ok = np.all(diff < 1e-3)

print("max diff = %f" % max_diff)
if rel_ok:
    print("test pass")
else:
    print("test failed")
    sys.exit(1)
