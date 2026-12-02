#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子测试数据生成脚本
生成 float16 类型的 self.bin 与 other.bin（4 维 ND，满足 broadcast 关系），
并用 numpy 计算按元素最大公约数作为期望输出 golden.bin。

用法:
    python3 gen_data.py [self_shape] [other_shape] [output_dir]
示例:
    python3 gen_data.py 2,3,4,5 1,3,4,1 ./data
"""

import os
import sys

import numpy as np


def parse_shape(text):
    dims = [int(x) for x in text.strip().split(",")]
    if len(dims) != 4:
        raise ValueError("Shape 必须为 4 维，例如 2,3,4,5")
    if any(d < 1 for d in dims):
        raise ValueError("各维大小必须为正整数")
    return dims


def broadcast_shape(a, b):
    out = []
    for da, db in zip(a, b):
        if da != db and da != 1 and db != 1:
            raise ValueError("输入 Shape 不满足 broadcast 关系")
        out.append(max(da, db))
    return out


def main():
    self_shape = parse_shape(sys.argv[1]) if len(sys.argv) > 1 else [2, 3, 4, 5]
    other_shape = parse_shape(sys.argv[2]) if len(sys.argv) > 2 else [1, 3, 4, 1]
    out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(123)
    # 值域 [1, 100] 的整数（以 float16 存储），保证 GCD 有意义且无精度损失
    low, high = 1, 100
    self_data = rng.integers(low, high + 1, size=self_shape).astype(np.float16)
    other_data = rng.integers(low, high + 1, size=other_shape).astype(np.float16)

    golden = np.gcd(self_data.astype(np.int32), other_data.astype(np.int32)).astype(np.float16)

    self_data.tofile(os.path.join(out_dir, "self.bin"))
    other_data.tofile(os.path.join(out_dir, "other.bin"))
    golden.tofile(os.path.join(out_dir, "golden.bin"))

    print("self  shape: {}".format(self_shape))
    print("other shape: {}".format(other_shape))
    print("out   shape: {} (broadcast 后)".format(broadcast_shape(self_shape, other_shape)))
    print("已生成: self.bin, other.bin, golden.bin -> {}".format(out_dir))


if __name__ == "__main__":
    main()
