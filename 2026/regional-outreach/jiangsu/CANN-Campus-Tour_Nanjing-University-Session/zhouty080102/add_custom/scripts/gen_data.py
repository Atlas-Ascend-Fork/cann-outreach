#!/usr/bin/env python3
"""生成 add_custom 算子的输入数据与 golden 结果。

输出三个 float16 二进制文件（ND 布局，shape 为 [n2, n1]）：
    x.bin      输入 x
    y.bin      输入 y
    golden.bin 期望输出 z = x + y
"""

import argparse
from pathlib import Path

import numpy as np

BLOCK_DIM = 8
TILE_NUM = 8
BUFFER_NUM = 2
ALIGN_ELEMENTS = BLOCK_DIM * TILE_NUM * BUFFER_NUM  # 128


def parse_args():
    parser = argparse.ArgumentParser(description="Generate input/golden data for add_custom")
    parser.add_argument("--n2", type=int, default=4, help="first dimension of the 2-D tensor")
    parser.add_argument("--n1", type=int, default=256, help="second dimension of the 2-D tensor")
    parser.add_argument("--output-dir", default="./data", help="directory to write .bin files")
    parser.add_argument("--seed", type=int, default=2026, help="random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    shape = (args.n2, args.n1)
    total = args.n2 * args.n1

    if args.n2 <= 0 or args.n1 <= 0:
        raise ValueError("n2 and n1 must be positive integers")
    if total % ALIGN_ELEMENTS != 0:
        raise ValueError(
            f"n2 * n1 = {total} must be divisible by {ALIGN_ELEMENTS} "
            f"(BLOCK_DIM * TILE_NUM * BUFFER_NUM)"
        )

    rng = np.random.default_rng(args.seed)
    x = rng.uniform(-2.0, 2.0, size=shape).astype(np.float16)
    y = rng.uniform(-2.0, 2.0, size=shape).astype(np.float16)
    z = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, array in (("x.bin", x), ("y.bin", y), ("golden.bin", z)):
        array.tofile(output_dir / name)
        print(f"wrote {output_dir / name}  shape={shape}  dtype=float16")


if __name__ == "__main__":
    main()
