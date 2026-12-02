#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_data.py — 为 gcd123 算子生成测试数据并计算期望结果。

用法:
    python3 gen_data.py [self_shape] [other_shape] [输出目录]
默认:
    self_shape  = 4,3,2,2
    other_shape = 4,1,2,1
输出:
    <输出目录>/input_self.npy / input_other.npy / expect_out.npy
"""

import os
import sys
import numpy as np


def gcd(a: int, b: int) -> int:
    a, b = abs(int(a)), abs(int(b))
    while b:
        a, b = b, a % b
    return a


def main():
    self_shape = tuple(int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "4,3,2,2").split(","))
    other_shape = tuple(int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "4,1,2,1").split(","))
    out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    # 校验 broadcast 关系
    if len(self_shape) != 4 or len(other_shape) != 4:
        raise ValueError("输入 Shape 必须为 4 维 [N4, N3, N2, N1]")
    for s, o in zip(self_shape, other_shape):
        if s != o and s != 1 and o != 1:
            raise ValueError("self 与 other 不满足 Broadcast 关系")

    rng = np.random.default_rng(123)
    # float16 可精确表示的小整数，保证 GCD 定义良好
    self_data = rng.integers(1, 50, size=self_shape).astype(np.float16)
    other_data = rng.integers(1, 50, size=other_shape).astype(np.float16)

    expect = np.gcd(self_data.astype(np.int32), other_data.astype(np.int32)).astype(np.float16)

    np.save(os.path.join(out_dir, "input_self.npy"), self_data)
    np.save(os.path.join(out_dir, "input_other.npy"), other_data)
    np.save(os.path.join(out_dir, "expect_out.npy"), expect)

    print("[INFO] self  shape:", self_data.shape)
    print("[INFO] other shape:", other_data.shape)
    print("[INFO] out   shape:", expect.shape)
    print("[INFO] 数据已生成到:", os.path.abspath(out_dir))


if __name__ == "__main__":
    main()
