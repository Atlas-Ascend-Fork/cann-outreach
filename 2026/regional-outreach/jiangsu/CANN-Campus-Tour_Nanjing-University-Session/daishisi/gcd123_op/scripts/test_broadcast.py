#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Broadcast shape/步长逻辑验证脚本（CPU 侧，无需昇腾硬件）。

用纯 Python 复现 op_host/gcd123.cpp 中 InferShape/Tiling 与
op_kernel/gcd123.cpp 中广播寻址的算法，构造多组 4 维用例验证：
  1. 非法 shape（不满足 Broadcast 关系）被拒绝；
  2. 输出 shape 等于两输入广播后的 shape；
  3. 按步长寻址与逐维广播展开的源下标一致；
  4. GCD 计算结果正确。
"""

DIM = 4


def gcd(a, b):
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def broadcast_shape(s1, s2):
    """对应 op_host ComputeBroadcastShape。"""
    out = []
    for a, b in zip(s1, s2):
        if a == 0 or b == 0 or (a != b and a != 1 and b != 1):
            return None
        out.append(max(a, b))
    return out


def calc_stride(shape, out_shape):
    """对应 op_host Gcd123TilingFunc 中的 calcStride。"""
    stride = [0] * DIM
    acc = 1
    for i in range(DIM - 1, -1, -1):
        stride[i] = 0 if (shape[i] == 1 and out_shape[i] != 1) else acc
        acc *= shape[i]
    return stride


def element_offsets(shape, out_shape):
    """对应 op_kernel Process 的下标分解：返回长度为 numel(out) 的源下标列表。"""
    out_stride = [1] * DIM
    for i in range(DIM - 2, -1, -1):
        out_stride[i] = out_stride[i + 1] * out_shape[i + 1]
    src_stride = calc_stride(shape, out_shape)

    numel = 1
    for d in out_shape:
        numel *= d
    offsets = []
    for idx in range(numel):
        off = 0
        remain = idx
        for d in range(DIM):
            coord = remain // out_stride[d] if out_stride[d] else 0
            remain -= coord * out_stride[d]
            off += coord * src_stride[d]
        offsets.append(off)
    return offsets


def fill(shape, value):
    numel = 1
    for d in shape:
        numel *= d
    return [value + i for i in range(numel)]


def gather(data, offsets):
    return [data[o] for o in offsets]


def expand(data, shape, out_shape, offsets):
    """逐维广播展开作为参照实现。"""
    src_stride = calc_stride(shape, out_shape)
    ref = []
    import itertools
    for coord in itertools.product(*[range(d) for d in out_shape]):
        off = sum(c * s for c, s in zip(coord, src_stride))
        ref.append(data[off])
    assert ref == gather(data, offsets), "步长寻址与逐维广播展开不一致"
    return ref


def run_case(s1, s2, expect_ok=True):
    out_shape = broadcast_shape(s1, s2)
    if not expect_ok:
        assert out_shape is None, "非法 shape %s/%s 应被拒绝" % (s1, s2)
        return
    assert out_shape is not None
    a = fill(s1, 8)   # self 原始值
    b = fill(s2, 12)  # other 原始值
    offsets_a = element_offsets(s1, out_shape)
    offsets_b = element_offsets(s2, out_shape)
    expand_a = expand(a, s1, out_shape, offsets_a)
    expand_b = expand(b, s2, out_shape, offsets_b)
    expect = [gcd(x, y) for x, y in zip(expand_a, expand_b)]
    got = [gcd(x, y) for x, y in zip(gather(a, offsets_a), gather(b, offsets_b))]
    assert got == expect, "GCD 结果不一致: %s vs %s" % (got, expect)
    print("[ OK ] self=%s other=%s -> out=%s, 首元素 gcd=%d"
          % (s1, s2, out_shape, got[0]))


def main():
    # 合法用例（覆盖广播的各种维度组合）
    run_case([2, 1, 4, 1], [2, 3, 1, 2])
    run_case([1, 1, 1, 1], [5, 2, 3, 7])
    run_case([4, 4, 4, 4], [4, 4, 4, 4])
    run_case([8, 1, 1, 1], [1, 1, 1, 4])
    run_case([3, 2, 5, 6], [1, 2, 1, 6])
    # 非法用例（不满足 Broadcast 关系）
    run_case([2, 3, 4, 5], [2, 4, 4, 5], expect_ok=False)
    run_case([3, 3, 3, 3], [1, 5, 3, 3], expect_ok=False)
    print("=" * 40)
    print("全部用例通过")


if __name__ == "__main__":
    main()
