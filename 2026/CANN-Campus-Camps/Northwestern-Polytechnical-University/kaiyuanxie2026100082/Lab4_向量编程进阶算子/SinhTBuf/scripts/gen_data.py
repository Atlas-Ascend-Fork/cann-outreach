"""为两个 Sinh 实验生成相同的 float32 输入与参考值。"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LENGTH = 8 * 2048


def gen_golden_data_simple():
    rng = np.random.default_rng(2026)
    x = rng.uniform(1, 10, size=LENGTH).astype(np.float32)
    x[:4] = [1, 2, 5, 10]  # 覆盖区间端点和中间值
    # CPU 参考值先以双精度计算，再舍入为与 NPU 一致的 float32。
    ref = np.sinh(x.astype(np.float64)).astype(np.float32)
    if not np.all((x >= 1) & (x <= 10)) or not np.isfinite(ref).all():
        raise ValueError("Invalid Sinh data")
    for name, data in [("input/input_x.bin", x), ("output/golden.bin", ref)]:
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data.tofile(path)
        np.testing.assert_array_equal(np.fromfile(path, dtype=np.float32), data)
        print(f"{name}: {data.size} values, {data.dtype}, {data.nbytes} bytes")
    print("x[:4] =", x[:4])
    print("golden[:4] =", ref[:4])
    print("[PASS] Sinh data")


if __name__ == "__main__":
    gen_golden_data_simple()
