#!/usr/bin/env python3
"""校验 atanh 算子输出 y_data.bin 与 numpy 基准 expect_data.bin"""
import numpy as np

try:
    y = np.fromfile("y_data.bin", dtype=np.float16)
    expect = np.fromfile("expect_data.bin", dtype=np.float16)
except FileNotFoundError as e:
    print(f"缺少文件: {e.filename}，请先运行 gen_data.py 并执行算子生成 y_data.bin")
    raise SystemExit(1)

n = min(len(y), len(expect))
# float16 精度容差
diff = np.abs(y[:n].astype(np.float32) - expect[:n].astype(np.float32))
bad = np.nonzero(diff > 1e-2)[0]

if len(bad) == 0:
    print(f"校验通过: 共 {n} 个元素")
else:
    print(f"校验失败: 不一致元素数={len(bad)}, 首个差异下标={bad[:5]}")
