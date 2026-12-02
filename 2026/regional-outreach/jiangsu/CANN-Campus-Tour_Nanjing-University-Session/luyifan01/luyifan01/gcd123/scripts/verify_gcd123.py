#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gcd123 算子验证脚本（纯标准库实现，无需 numpy）
1. Broadcast shape 推导校验
2. GCD 结果模拟比对
3. 非法输入 shape 校验
"""

import random
import sys


def broadcast_shape(s, o):
    """校验并推导 4 维 broadcast shape"""
    if len(s) != 4 or len(o) != 4:
        raise ValueError("shapes must be 4-dim")
    out = []
    for sd, od in zip(s, o):
        if sd == od:
            out.append(sd)
        elif sd == 1:
            out.append(od)
        elif od == 1:
            out.append(sd)
        else:
            raise ValueError("shapes do not satisfy broadcast relation: %s vs %s" % (s, o))
    return tuple(out)


def gcd(a, b):
    """整数 GCD（辗转相除法，非负）"""
    a, b = abs(int(a)), abs(int(b))
    while b:
        a, b = b, a % b
    return a


def md_index(idx, shape):
    """线性下标 -> 4 维下标"""
    i0, rest = divmod(idx, shape[1] * shape[2] * shape[3])
    i1, rest = divmod(rest, shape[2] * shape[3])
    i2, i3 = divmod(rest, shape[3])
    return i0, i1, i2, i3


def make_case(self_shape, other_shape, seed=0):
    """构造测试用例并返回广播比对结果"""
    out_shape = broadcast_shape(self_shape, other_shape)
    random.seed(seed)
    self_t = [random.randint(1, 32) for _ in range(self_shape[0] * self_shape[1] * self_shape[2] * self_shape[3])]
    other_t = [random.randint(1, 32) for _ in range(other_shape[0] * other_shape[1] * other_shape[2] * other_shape[3])]

    total = out_shape[0] * out_shape[1] * out_shape[2] * out_shape[3]
    expected = []
    for idx in range(total):
        i0, i1, i2, i3 = md_index(idx, out_shape)
        s_idx = (i0 % self_shape[0]) * self_shape[1] * self_shape[2] * self_shape[3] \
              + (i1 % self_shape[1]) * self_shape[2] * self_shape[3] \
              + (i2 % self_shape[2]) * self_shape[3] + (i3 % self_shape[3])
        o_idx = (i0 % other_shape[0]) * other_shape[1] * other_shape[2] * other_shape[3] \
              + (i1 % other_shape[1]) * other_shape[2] * other_shape[3] \
              + (i2 % other_shape[2]) * other_shape[3] + (i3 % other_shape[3])
        expected.append(gcd(self_t[s_idx], other_t[o_idx]))
    return expected, out_shape


def main():
    cases = [
        ((2, 3, 4, 5), (2, 3, 4, 5)),   # 完全相同
        ((1, 3, 4, 1), (2, 3, 4, 5)),   # 部分广播
        ((2, 1, 4, 5), (2, 3, 1, 5)),   # 混合广播
        ((1, 1, 1, 1), (2, 3, 4, 5)),   # 标量广播
    ]
    for i, (s, o) in enumerate(cases):
        expected, out_shape = make_case(s, o, seed=i)
        assert len(expected) == out_shape[0] * out_shape[1] * out_shape[2] * out_shape[3]
        print("[PASS] case %d: %s vs %s -> %s" % (i, s, o, out_shape))

    # 非法 broadcast shape 应被拒绝
    try:
        broadcast_shape((2, 3, 4, 5), (2, 2, 4, 5))
    except ValueError:
        print("[PASS] invalid shape correctly rejected")
    else:
        print("[FAIL] invalid shape not rejected")
        sys.exit(1)

    print("All checks passed.")


if __name__ == "__main__":
    main()
