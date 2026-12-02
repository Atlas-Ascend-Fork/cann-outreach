#!/usr/bin/env python3
"""生成 add_custom 算子的测试数据。

用法:
    python3 gen_data.py <shape_n2> <shape_n1> <output_dir>

生成:
    <output_dir>/x.bin  输入 x（float16, little-endian）
    <output_dir>/y.bin  输入 y
    <output_dir>/z_gold.bin  期望输出 z = x + y（float16）
"""

import sys

import numpy as np


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 1
    n2, n1, out_dir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]

    rng = np.random.default_rng(42)
    x = rng.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    y = rng.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    z_gold = (x + y).astype(np.float16)

    x.tofile(f"{out_dir}/x.bin")
    y.tofile(f"{out_dir}/y.bin")
    z_gold.tofile(f"{out_dir}/z_gold.bin")
    print(f"[OK] shape=({n2},{n1}), 已生成 x.bin / y.bin / z_gold.bin 到 {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
