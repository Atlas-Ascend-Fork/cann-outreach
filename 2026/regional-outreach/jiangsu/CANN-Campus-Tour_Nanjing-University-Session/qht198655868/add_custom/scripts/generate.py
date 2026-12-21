"""生成用于设备验证的连续小端 FP16 输入。"""
from pathlib import Path
import sys
import numpy as np

out = Path(sys.argv[1])
rows, cols = map(int, sys.argv[2:4])
if min(rows, cols) < 1 or rows * cols > 2**32 - 1:
    raise ValueError("形状超出算子范围")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
for name in ("x", "y"):
    values = rng.integers(-256, 257, (rows, cols)) / 32
    values.astype("<f2").tofile(out / (name + ".bin"))
