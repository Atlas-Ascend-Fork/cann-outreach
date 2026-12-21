"""比较设备输出与 NumPy 逐元素加法结果。"""
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
def read(name):
    return np.frombuffer((root / (name + ".bin")).read_bytes(), dtype="<f2")

x, y, z = map(read, ("x", "y", "z"))
if not x.size or x.shape != y.shape or x.shape != z.shape:
    raise ValueError("请检查三个文件的元素数量")
np.testing.assert_array_equal(z, x + y)
print(f"通过，共 {z.size} 个元素")
