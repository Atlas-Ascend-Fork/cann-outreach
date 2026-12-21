"""生成 AddRelu 的两个 ND 输入和 NumPy 参考结果。"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LENGTH = 8 * 2048


def gen_golden_data_simple(dtype):
    rng = np.random.default_rng(2026)
    x, y = rng.uniform(-10, 10, size=(2, LENGTH)).astype(dtype)
    # 前四项覆盖负和、零和、正和及混合符号。
    x[:4] = [-10, 5, 10, -3]
    y[:4] = [-10, -5, 10, 7]
    golden = np.maximum(x + y, dtype.type(0))
    np.testing.assert_array_equal(golden[:4], [0, 0, 20, 4])

    files = [("input/input_x.bin", x), ("input/input_y.bin", y),
             ("output/golden.bin", golden)]
    for name, data in files:
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data.tofile(path)
        np.testing.assert_array_equal(np.fromfile(path, dtype=dtype), data)
        print(f"{name}: {data.size} values, {data.dtype}, {data.nbytes} bytes")
    print("golden[:4] =", golden[:4])
    print("[PASS] AddRelu data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    gen_golden_data_simple(np.dtype(parser.parse_args().dtype))
