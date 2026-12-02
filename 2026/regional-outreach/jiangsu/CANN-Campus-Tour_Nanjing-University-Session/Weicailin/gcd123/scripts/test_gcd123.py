#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_gcd123.py —— CPU 侧单元测试（无需 NPU，任意环境可运行）。

覆盖：
  1. 数学正确性：Gcd123 参考实现 vs Python 内置 math.gcd
  2. 边界值：0 / 1 / ±Inf / NaN
  3. Tiling 分核策略：镜像 op_kernel Init 的切分逻辑
     （区间不重叠、无遗漏、起点 64B 对齐、总量守恒）
  4. 4 维下标拆分与 broadcast 映射：镜像 op_kernel Process 的索引逻辑，
     与 numpy broadcast 逐元素交叉验证
pytest 可直接收集；也可直接执行：python3 test_gcd123.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import gcd123_reference, half_to_abs_int

HALF_CACHE_LINE_ELEMS = 32  # 64B DataCache 行 / 2B float16，与 kernel 一致
BLOCK_DIM = 16              # 与 op_host/gcd123.cpp 中 BLOCK_DIM 一致


# ---------- 数学正确性 ----------
def test_math_matches_python_gcd():
    rng = np.random.RandomState(0)
    a = rng.randint(1, 2048, size=(6, 7)).astype(np.float16)
    b = rng.randint(1, 2048, size=(6, 7)).astype(np.float16)
    ref = gcd123_reference(a, b)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            expected = math.gcd(int(a[i, j]), int(b[i, j]))
            assert int(ref[i, j]) == expected, f"({i},{j}): ref={ref[i, j]} exp={expected}"


def test_edge_zero():
    a = np.array([0, 5, 0, 7, 12], dtype=np.float16)
    b = np.array([0, 0, 9, 0, 18], dtype=np.float16)
    ref = gcd123_reference(a, b)
    assert [int(v) for v in ref] == [0, 5, 9, 7, 6]


def test_edge_one():
    a = np.array([1, 1, 100], dtype=np.float16)
    b = np.array([9, 11, 200], dtype=np.float16)
    ref = gcd123_reference(a, b)
    assert [int(v) for v in ref] == [1, 1, 100]


def test_edge_inf_nan():
    a = np.array([np.inf, np.nan, -6.0], dtype=np.float16)
    b = np.array([6.0, 5.0, -4.0], dtype=np.float16)
    ref = gcd123_reference(a, b)
    # inf -> 65504: gcd(65504, 6) = 2；nan -> 0: gcd(0, 5) = 5；gcd(6, 4) = 2
    assert [int(v) for v in ref] == [2, 5, 2]


def test_half_to_abs_int_rounding():
    x = np.array([2.0, 2.5, -2.5, 3.0, -3.0], dtype=np.float16)
    r = half_to_abs_int(x)
    assert [int(v) for v in r] == [2, 3, 3, 3, 3]


# ---------- Tiling 分核策略（镜像 kernel Init） ----------
def core_split(total_length, block_dim=BLOCK_DIM, align=HALF_CACHE_LINE_ELEMS):
    """按 kernel Init 逻辑返回每核的 (start, end) 线性区间。"""
    block_length = (total_length + block_dim - 1) // block_dim
    block_length = (block_length + align - 1) // align * align
    cores = []
    for i in range(block_dim):
        start = min(i * block_length, total_length)
        end = min(i * block_length + block_length, total_length)
        cores.append((start, end))
    return cores


def test_core_split_coverage():
    """分片连续无重叠、无遗漏，首段从 0 起、末段到 total 止"""
    for total in [1, 31, 32, 33, 100, 1000, 4096, 16384, 20001]:
        nonempty = [(s, e) for s, e in core_split(total) if s < e]
        assert nonempty, f"无有效核 total={total}"
        assert nonempty[0][0] == 0, f"首核必须从 0 起 total={total}"
        assert nonempty[-1][1] == total, f"末核必须到 total 止 total={total}"
        for i in range(1, len(nonempty)):
            assert nonempty[i][0] == nonempty[i - 1][1], f"缺口/重叠 total={total}"


def test_core_split_alignment():
    """非空核起点必须 64B（32 个 float16）对齐"""
    align = HALF_CACHE_LINE_ELEMS
    for total in [100, 1000, 4096, 20001]:
        for s, e in core_split(total):
            if s < e:
                assert s % align == 0, f"起点 {s} 未对齐 total={total}"


# ---------- 4 维下标拆分与 broadcast 映射（镜像 kernel Process） ----------
def out_linear_to_4d(lin, shape):
    """输出线性下标 -> 4 维下标 (i4, i3, i2, i1)（行主序）。"""
    n4, n3, n2, n1 = shape
    s0 = n3 * n2 * n1
    s1 = n2 * n1
    s2 = n1
    i4 = lin // s0
    r = lin % s0
    i3 = r // s1
    r = r % s1
    i2 = r // s2
    i1 = r % s2
    return i4, i3, i2, i1


def broadcast_index(idx4, input_shape):
    """按 broadcast 关系把输出 4 维下标映射到输入线性下标（输入维为 1 时折叠为 0）。"""
    n4, n3, n2, n1 = input_shape
    strides = [n3 * n2 * n1, n2 * n1, n1, 1]
    idx = 0
    for d in range(4):
        if input_shape[d] > 1:
            idx += idx4[d] * strides[d]
    return idx


def test_index_roundtrip():
    """线性下标 -> 4 维 -> 线性下标 往返一致"""
    shape = (4, 3, 2, 2)
    total = 4 * 3 * 2 * 2
    for lin in range(total):
        i = out_linear_to_4d(lin, shape)
        n4, n3, n2, n1 = shape
        recomputed = ((i[0] * n3 + i[1]) * n2 + i[2]) * n1 + i[3]
        assert recomputed == lin, f"lin={lin} i={i} recomputed={recomputed}"


def test_broadcast_mapping_matches_numpy():
    """kernel 的 broadcast 索引映射与 numpy broadcast_arrays 逐元素一致"""
    self_shape = (4, 1, 2, 1)
    other_shape = (1, 3, 1, 2)
    out_shape = (4, 3, 2, 2)
    self_flat = np.arange(np.prod(self_shape), dtype=np.int64).reshape(self_shape)
    other_flat = np.arange(np.prod(other_shape), dtype=np.int64).reshape(other_shape)
    sb, ob = np.broadcast_arrays(self_flat, other_flat)
    for lin in range(int(np.prod(out_shape))):
        i = out_linear_to_4d(lin, out_shape)
        assert int(self_flat.flat[broadcast_index(i, self_shape)]) == int(sb[tuple(i)]), \
            f"self 映射不一致 lin={lin} i={i}"
        assert int(other_flat.flat[broadcast_index(i, other_shape)]) == int(ob[tuple(i)]), \
            f"other 映射不一致 lin={lin} i={i}"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed")
    sys.exit(1 if failed else 0)
