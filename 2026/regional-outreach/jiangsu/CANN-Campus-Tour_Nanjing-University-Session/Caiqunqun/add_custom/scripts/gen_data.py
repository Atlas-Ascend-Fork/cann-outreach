# ============================================================================
# 测试数据生成脚本 — AddCustom
# ============================================================================

import numpy as np
import os

from golden import compute_golden

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 2D ND shape: [N2, N1], dtype=float16
shape = (128, 100)
total_length = int(np.prod(shape))
dtype = np.float16

# 生成输入数据，取值范围控制在 [-8, 8] 以保证 FP16 精度稳定
x = np.random.uniform(-8.0, 8.0, total_length).astype(dtype)
y = np.random.uniform(-8.0, 8.0, total_length).astype(dtype)

x.tofile("input/input_x.bin")
y.tofile("input/input_y.bin")

# 计算 golden
golden = compute_golden(x, y)
golden.tofile("output/golden.bin")

print(f"Generated test data:")
print(f"  shape:  {shape}")
print(f"  dtype:  {dtype}")
print(f"  total:  {total_length} elements = {total_length * 2} bytes")
print(f"  input/input_x.bin:  min={x.min():.4f}, max={x.max():.4f}")
print(f"  input/input_y.bin:  min={y.min():.4f}, max={y.max():.4f}")
print(f"  output/golden.bin:  min={golden.min():.6f}, max={golden.max():.6f}")
