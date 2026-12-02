#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py —— Gcd123 算子测试数据生成脚本

生成 float16 的 self.bin / other.bin，以及按辗转相除法计算的期望输出 golden.bin。
用法:
    python3 gen_data.py --shape 2,3,4,5 --other-shape 1,3,4,1 --out-dir ./data
"""
import argparse
import os

import numpy as np


def parse_shape(text):
    shape = [int(x) for x in text.split(",")]
    if len(shape) != 4:
        raise ValueError("shape 必须是 4 维，如 2,3,4,5")
    return shape


def main():
    parser = argparse.ArgumentParser(description="Gcd123 测试数据生成")
    parser.add_argument("--shape", type=str, default="2,3,4,5", help="self 的 4 维 shape")
    parser.add_argument("--other-shape", type=str, default="1,3,4,1", help="other 的 4 维 shape（须与 self 满足广播）")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    parser.add_argument("--out-dir", type=str, default="./data", help="输出目录")
    args = parser.parse_args()

    self_shape = parse_shape(args.shape)
    other_shape = parse_shape(args.other_shape)

    # 广播关系校验
    for a, b in zip(self_shape, other_shape):
        if a != b and a != 1 and b != 1:
            raise ValueError("self 与 other 不满足 Broadcast 关系")

    rng = np.random.default_rng(args.seed)
    # 最大公约数运算要求元素为可被 float16 精确表示的整数，取值范围 (0, 2048)
    self_data = rng.integers(1, 2048, size=self_shape).astype(np.float16)
    other_data = rng.integers(1, 2048, size=other_shape).astype(np.float16)

    golden = np.gcd(self_data.astype(np.int64), other_data.astype(np.int64)).astype(np.float16)

    os.makedirs(args.out_dir, exist_ok=True)
    self_data.tofile(os.path.join(args.out_dir, "self.bin"))
    other_data.tofile(os.path.join(args.out_dir, "other.bin"))
    golden.tofile(os.path.join(args.out_dir, "golden.bin"))
    print("已生成:")
    print("  self  shape =", self_shape, "-> self.bin")
    print("  other shape =", other_shape, "-> other.bin")
    print("  out   shape =", np.broadcast_shapes(self_shape, other_shape), "-> golden.bin")


if __name__ == "__main__":
    main()
