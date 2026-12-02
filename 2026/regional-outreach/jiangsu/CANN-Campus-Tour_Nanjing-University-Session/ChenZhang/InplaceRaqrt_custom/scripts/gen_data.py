#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 InplaceRsqrt 算子的测试数据与 golden 结果。

用法：
    python gen_data.py --shape 2,3,16,32 --out .
输出：
    input_self.bin   输入张量（float16，ND，行优先，shape = N4*N3*N2*N1）
    golden_self.bin  期望结果（float16，1/sqrt(self)）

注意：1/sqrt(x) 只在 x > 0 有定义，因此输入取值范围取 (0.25, 4.0)。
"""

import argparse
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="InplaceRsqrt 算子测试数据生成")
    parser.add_argument("--shape", default="2,3,16,32",
                        help="4 维 shape，形如 N4,N3,N2,N1，默认 2,3,16,32")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    parser.add_argument("--out", default=".", help="输出目录")
    args = parser.parse_args()

    shape = [int(v) for v in args.shape.split(",")]
    if len(shape) != 4:
        raise SystemExit(f"shape 必须是 4 维，例如 2,3,16,32，当前为 {args.shape}")

    rng = np.random.default_rng(args.seed)
    # 取值覆盖 (0,1) 与 (1,4) 两段，既能看出放大也能看出缩小
    x = rng.uniform(0.25, 4.0, size=shape).astype(np.float16)
    golden = (1.0 / np.sqrt(x.astype(np.float32))).astype(np.float16)

    os.makedirs(args.out, exist_ok=True)
    x.tofile(os.path.join(args.out, "input_self.bin"))
    golden.tofile(os.path.join(args.out, "golden_self.bin"))

    print(f"shape      : {shape}  (total {x.size} elements)")
    print(f"dtype      : {x.dtype}")
    print(f"input      : {os.path.join(args.out, 'input_self.bin')} ({x.nbytes} bytes)")
    print(f"golden     : {os.path.join(args.out, 'golden_self.bin')} ({golden.nbytes} bytes)")
    print(f"x  范围    : [{float(x.min()):.4f}, {float(x.max()):.4f}]")
    print(f"y  范围    : [{float(golden.min()):.4f}, {float(golden.max()):.4f}]")


if __name__ == "__main__":
    main()
