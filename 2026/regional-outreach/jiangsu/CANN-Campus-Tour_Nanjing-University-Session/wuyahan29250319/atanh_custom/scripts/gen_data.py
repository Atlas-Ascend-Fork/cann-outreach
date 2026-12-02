#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 AtanhCustom 算子的测试输入和参考结果。

用法示例：
    python3 scripts/gen_data.py --length 32768 --out-dir output

输出文件：
    <out-dir>/x.bin      输入 x，按行主序连续存放
    <out-dir>/golden.bin 参考结果 atanh(x)

输入取值范围限定在 (-1, 1) 内（atanh 的定义域）。
"""

import argparse
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="生成 AtanhCustom 算子的测试数据")
    parser.add_argument("--length", type=int, default=32768, help="元素个数，默认 32768")
    parser.add_argument("--shape", type=int, nargs=4, metavar=("N4", "N3", "N2", "N1"),
                        default=None, help="4 维 shape [N4, N3, N2, N1]，与 --length 二选一")
    parser.add_argument("--out-dir", default="output", help="输出目录，默认 ./output")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子，保证结果可复现")
    parser.add_argument("--bound", type=float, default=0.99, help="取值上界，取值范围为 (-bound, bound)")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.shape is not None:
        if any(s <= 0 for s in args.shape):
            raise SystemExit("--shape 的每一维必须为正整数")
        length = int(np.prod(args.shape))
        shape_desc = f"{list(args.shape)}"
    else:
        if args.length <= 0:
            raise SystemExit("--length 必须为正整数")
        length = args.length
        shape_desc = f"{length} 个元素"

    if not (0.0 < args.bound < 1.0):
        raise SystemExit("--bound 必须在 (0, 1) 内，保证落在 atanh 定义域 (-1, 1)")

    dtype = np.float16
    rng = np.random.default_rng(args.seed)
    x = rng.uniform(-args.bound, args.bound, length).astype(dtype)
    # float16 量化的参考结果也按 float16 计算，避免引入额外偏差
    golden = np.arctanh(x.astype(np.float32)).astype(dtype)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x.tofile(out_dir / "x.bin")
    golden.tofile(out_dir / "golden.bin")

    print(f"数据类型 : float16")
    print(f"shape    : {shape_desc}")
    print(f"元素个数 : {length}（{length * np.dtype(dtype).itemsize} 字节 / 个文件）")
    print(f"输出目录 : {out_dir.resolve()}")
    print(f"前 5 个结果: x={x[:5].tolist()} y={golden[:5].tolist()}")


if __name__ == "__main__":
    main()
