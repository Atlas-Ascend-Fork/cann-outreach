#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试数据生成脚本 —— Gcd123 算子（float16，4D broadcast）

生成 4D float16 整数测试数据（含负值与 0），以行主序（ND）写入 .bin：
  build/data/input_self.bin   —— self 输入（shape SELF_SHAPE）
  build/data/input_other.bin  —— other 输入（shape OTHER_SHAPE）

两个 shape 满足标准 broadcast 关系，输出 shape 为 broadcast 结果。
修改本文件顶部的 SELF_SHAPE / OTHER_SHAPE 可切换测试用例。
"""
import os
import numpy as np

# [CONFIG] 4D shape 配置 [N4, N3, N2, N1]
SELF_SHAPE = (2, 1, 8, 16)
OTHER_SHAPE = (2, 3, 1, 1)

RANDOM_SEED = 42
# float16 对 [0, 2048] 内的整数均可精确表示；取 1024 保证精度且减小 gcd 迭代次数
VALUE_RANGE = (1, 1024)


def compute_broadcast_shape(self_shape, other_shape):
    """标准 broadcast 规则：尾部对齐，逐维相等或其一为 1"""
    if len(self_shape) != len(other_shape):
        raise ValueError("两个输入都必须是 4 维")
    out = []
    for a, b in zip(self_shape, other_shape):
        if a == b:
            out.append(a)
        elif a == 1:
            out.append(b)
        elif b == 1:
            out.append(a)
        else:
            raise ValueError(f"shape 不满足 broadcast: {self_shape} vs {other_shape}")
    return tuple(out)


def make_int_data(shape, seed, zero_ratio=0.05, neg_ratio=0.10):
    """生成含 0 与负值的整数 float16 张量"""
    rng = np.random.default_rng(seed)
    vals = rng.integers(VALUE_RANGE[0], VALUE_RANGE[1] + 1, size=shape)
    total = int(np.prod(shape))
    if zero_ratio > 0:
        idx = rng.choice(total, size=int(total * zero_ratio), replace=False)
        vals.flat[idx] = 0
    if neg_ratio > 0:
        idx = rng.choice(total, size=int(total * neg_ratio), replace=False)
        vals.flat[idx] = -np.abs(vals.flat[idx])
    return vals.astype(np.float16)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.normpath(os.path.join(here, "..", "build", "data"))
    os.makedirs(data_dir, exist_ok=True)

    bc_shape = compute_broadcast_shape(SELF_SHAPE, OTHER_SHAPE)

    self_arr = make_int_data(SELF_SHAPE, RANDOM_SEED)
    other_arr = make_int_data(OTHER_SHAPE, RANDOM_SEED + 1)

    self_path = os.path.join(data_dir, "input_self.bin")
    other_path = os.path.join(data_dir, "input_other.bin")
    self_arr.tofile(self_path)
    other_arr.tofile(other_path)

    print(f"self  shape {SELF_SHAPE} -> {self_path} ({os.path.getsize(self_path)} bytes)")
    print(f"other shape {OTHER_SHAPE} -> {other_path} ({os.path.getsize(other_path)} bytes)")
    print(f"broadcast 输出 shape {bc_shape}，总元素数 {int(np.prod(bc_shape))}")


if __name__ == "__main__":
    main()
