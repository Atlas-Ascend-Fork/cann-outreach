#!/usr/bin/env python3
"""Relu 算子测试参考数据生成（确定性）。

生成 4 维 float16 输入 [N4, N3, N2, N1] 与期望输出 y = max(0, x)，
供 msopst / 手工 ACL 验证时比对。

用法:
    python3 gen_ref_data.py --out_dir ./data
输出:
    ./data/input_x.npy      输入张量 (float16, 4D)
    ./data/expected_y.npy   期望输出 (float16, 4D)
"""

import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Generate reference data for Relu operator")
    parser.add_argument("--out_dir", type=str, default="./data",
                        help="输出目录（默认 ./data）")
    parser.add_argument("--shape", type=int, nargs=4, default=[2, 4, 8, 16],
                        metavar=("N4", "N3", "N2", "N1"),
                        help="输入张量 4 维形状（默认 2 4 8 16）")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rng = np.random.default_rng(2026)
    # 覆盖正负值，验证负数被置 0、正数保留
    x = rng.standard_normal(tuple(args.shape)).astype(np.float16)
    y = np.maximum(x, 0).astype(np.float16)

    in_path = os.path.join(args.out_dir, "input_x.npy")
    out_path = os.path.join(args.out_dir, "expected_y.npy")
    np.save(in_path, x)
    np.save(out_path, y)

    neg_ratio = float(np.count_nonzero(x < 0)) / x.size
    print(f"input:    {in_path}  shape={tuple(args.shape)} dtype={x.dtype}")
    print(f"expected: {out_path} shape={tuple(args.shape)} dtype={y.dtype}")
    print(f"负数占比: {neg_ratio:.2%}（Relu 后这些位置应为 0）")


if __name__ == "__main__":
    main()
