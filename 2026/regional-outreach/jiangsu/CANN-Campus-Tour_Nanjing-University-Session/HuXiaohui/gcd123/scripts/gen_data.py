#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Gcd123 算子测试数据。

产物（均为 float16、ND 排布的二进制文件）：
    self.bin        输入 self
    other.bin       输入 other（与 self 满足 broadcast 关系）
    golden_out.bin  期望输出（按 int 语义求 GCD 后转回 float16）
    out_shape.txt   broadcast 后的输出形状，供校验脚本使用

用法示例：
    python3 gen_data.py --self-shape 8,3,4,16 --other-shape 8,1,4,1 --out-dir data
"""
import argparse
import os
import sys

import numpy as np


def parse_shape(text):
    dims = [int(x) for x in text.strip().split(",")]
    if len(dims) != 4 or any(d <= 0 for d in dims):
        raise ValueError("形状必须为 4 个正整数维度，形如 N4,N3,N2,N1")
    return dims


def broadcast_shape(self_shape, other_shape):
    out_shape = []
    for s, o in zip(self_shape, other_shape):
        if s == o or o == 1:
            out_shape.append(s)
        elif s == 1:
            out_shape.append(o)
        else:
            raise ValueError("输入不满足 broadcast 关系: %s vs %s" % (self_shape, other_shape))
    return tuple(out_shape)


def main():
    parser = argparse.ArgumentParser(description="Gcd123 测试数据生成")
    parser.add_argument("--self-shape", default="8,3,4,16", help="self 形状，逗号分隔的 4 维")
    parser.add_argument("--other-shape", default="8,1,4,1", help="other 形状，需与 self 满足 broadcast 关系")
    parser.add_argument("--max-value", type=int, default=100, help="随机整数幅度上限")
    parser.add_argument("--seed", type=int, default=1234, help="随机种子")
    parser.add_argument("--out-dir", default="data", help="数据输出目录")
    args = parser.parse_args()

    self_shape = parse_shape(args.self_shape)
    other_shape = parse_shape(args.other_shape)
    out_shape = broadcast_shape(self_shape, other_shape)

    rng = np.random.default_rng(args.seed)
    self_data = rng.integers(1, args.max_value + 1, size=self_shape).astype(np.float16)
    other_data = rng.integers(1, args.max_value + 1, size=other_shape).astype(np.float16)
    # 期望输出：GCD 按整数语义计算，再转回 float16
    golden = np.gcd(self_data.astype(np.int64), other_data.astype(np.int64)).astype(np.float16)

    os.makedirs(args.out_dir, exist_ok=True)
    self_data.tofile(os.path.join(args.out_dir, "self.bin"))
    other_data.tofile(os.path.join(args.out_dir, "other.bin"))
    golden.tofile(os.path.join(args.out_dir, "golden_out.bin"))
    with open(os.path.join(args.out_dir, "out_shape.txt"), "w") as f:
        f.write(",".join(str(d) for d in out_shape) + "\n")

    print("[gen_data] self  shape = %s -> %s/self.bin" % (self_shape, args.out_dir))
    print("[gen_data] other shape = %s -> %s/other.bin" % (other_shape, args.out_dir))
    print("[gen_data] out   shape = %s -> %s/golden_out.bin" % (out_shape, args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
