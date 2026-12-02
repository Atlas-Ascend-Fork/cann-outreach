#!/usr/bin/env python3
"""生成 atanh 算子的测试输入数据。

生成 4 维 shape [N4, N3, N2, N1] 的 float16 输入 x.bin，取值范围 (-1, 1)，
保证 atanh 定义域合法。

用法:
    python3 gen_data.py --shape 4 8 8 8 --output ./data/x.bin
"""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Generate input data for atanh op")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 8, 8, 8],
                        help="4-dim shape [N4, N3, N2, N1]")
    parser.add_argument("--output", type=str, default="./data/x.bin",
                        help="output bin file path")
    parser.add_argument("--seed", type=int, default=2026, help="random seed")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    # (-1, 1) 区间内取值，避免越界
    data = rng.uniform(-0.99, 0.99, size=tuple(args.shape)).astype(np.float16)

    with open(args.output, "wb") as f:
        f.write(data.tobytes())

    print(f"shape={list(args.shape)}, dtype=float16, elements={data.size}")
    print(f"input data saved to {args.output}")


if __name__ == "__main__":
    main()
