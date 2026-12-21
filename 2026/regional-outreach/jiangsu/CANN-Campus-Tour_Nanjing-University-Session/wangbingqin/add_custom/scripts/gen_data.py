#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的 2D float16 测试输入与 Golden 参考输出。

用法示例:
    python3 scripts/gen_data.py --n2 128 --n1 256 --out-dir ./test_data
"""

import argparse
import os
import numpy as np


def generate_data(n2: int, n1: int, out_dir: str, seed: int = 42) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    x = rng.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    y = rng.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.tofile(os.path.join(out_dir, "input_x.bin"))
    y.tofile(os.path.join(out_dir, "input_y.bin"))
    golden.tofile(os.path.join(out_dir, "golden.bin"))

    print(
        f"[INFO] Generated 2D float16 ND data with shape [{n2}, {n1}] in '{out_dir}': "
        f"input_x.bin, input_y.bin, golden.bin"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate test data for add_custom (2D float16 ND).")
    parser.add_argument("--n2", type=int, default=128, help="First dimension N2 (default: 128)")
    parser.add_argument("--n1", type=int, default=256, help="Second dimension N1 (default: 256)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out-dir", type=str, default="test_data", help="Output directory")
    args = parser.parse_args()

    if args.n2 <= 0 or args.n1 <= 0:
        raise ValueError(f"Dimensions must be positive, got [{args.n2}, {args.n1}]")

    generate_data(args.n2, args.n1, args.out_dir, args.seed)


if __name__ == "__main__":
    main()
