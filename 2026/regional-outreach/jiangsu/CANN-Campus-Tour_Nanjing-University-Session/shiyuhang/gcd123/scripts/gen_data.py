#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 gcd123 算子测试数据：
  - self.bin / other.bin : float16 输入数据（按 4 维 Shape 平铺写入）
  - expected.bin         : 按 Broadcast + GCD 计算的期望输出
可通过命令行参数指定两个输入的 4 维 Shape（须满足 Broadcast 关系）。
"""
import argparse
import math
import os
import struct

import numpy as np


def broadcast_shapes(s1, s2):
    out = []
    for a, b in zip(s1, s2):
        if a != b and a != 1 and b != 1:
            raise ValueError("Shapes %s 与 %s 不满足 Broadcast 关系" % (s1, s2))
        out.append(max(a, b))
    return out


def main():
    parser = argparse.ArgumentParser(description="gcd123 test data generator")
    parser.add_argument("--self-shape", type=int, nargs=4, default=[2, 1, 4, 1])
    parser.add_argument("--other-shape", type=int, nargs=4, default=[1, 2, 1, 4])
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args()

    s1, s2 = list(args.self_shape), list(args.other_shape)
    out_shape = broadcast_shapes(s1, s2)

    rng = np.random.RandomState(2024)
    # 生成 [1, 60] 内的整数并以 float16 承载，保证 GCD 语义明确
    self_data = rng.randint(1, 61, size=s1).astype(np.float16)
    other_data = rng.randint(1, 61, size=s2).astype(np.float16)

    expected = np.zeros(out_shape, dtype=np.float16)
    it = np.nditer(expected, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        a = self_data[tuple(0 if s1[d] == 1 else idx[d] for d in range(4))]
        b = other_data[tuple(0 if s2[d] == 1 else idx[d] for d in range(4))]
        expected[idx] = np.float16(math.gcd(int(a), int(b)))
        it.iternext()

    os.makedirs(args.out_dir, exist_ok=True)
    self_data.tofile(os.path.join(args.out_dir, "self.bin"))
    other_data.tofile(os.path.join(args.out_dir, "other.bin"))
    expected.tofile(os.path.join(args.out_dir, "expected.bin"))

    print("[INFO] self  shape = %s" % s1)
    print("[INFO] other shape = %s" % s2)
    print("[INFO] out   shape = %s (Broadcast 后)" % out_shape)
    print("[INFO] 已生成 self.bin / other.bin / expected.bin 至 %s" % os.path.abspath(args.out_dir))


if __name__ == "__main__":
    main()
