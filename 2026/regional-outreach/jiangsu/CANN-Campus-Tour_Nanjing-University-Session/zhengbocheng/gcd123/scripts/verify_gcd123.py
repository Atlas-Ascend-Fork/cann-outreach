#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gcd123 算子算法验证脚本（CPU 参考实现）。

本脚本不依赖 Ascend 环境，用纯 Python 的独立参考路径验证本工程实现的计算语义：

  1. Broadcast 规则：self/other 满足 4D 广播关系，out Shape 为广播后 Shape；
  2. 索引映射：out 线性索引 -> self/other 线性索引
     （与 op_host/gcd123/gcd123.cpp、op_kernel/gcd123/gcd123.h 中的映射逻辑一致，
       并用"按重复展开"的独立实现交叉验证）；
  3. GCD 语义：float16 整数化、负数取绝对值、欧几里得算法、gcd(0, 0) = 0
     （以 math.gcd 为真值）。

运行：  python3 scripts/verify_gcd123.py
退出码：0 = 全部通过；1 = 存在失败用例。
"""

import math
import random
import sys

DIM = 4

# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def pad4(shape):
    """将 shape 补齐为 4 维（高位补 1）。"""
    shape = list(shape)
    while len(shape) < DIM:
        shape.insert(0, 1)
    assert len(shape) == DIM, shape
    return shape


def stride_of(shape):
    """计算分维内步长与总元素数（行主序，dim0 最外层）。"""
    strides = [1] * DIM
    total = 1
    for d in range(DIM - 1, -1, -1):
        strides[d] = total
        total *= shape[d]
    return strides, total


def broadcast_shape(s, o):
    """计算 4D 广播输出 shape；不满足广播关系时抛异常。"""
    out = []
    for sd, od in zip(s, o):
        if sd == od:
            out.append(sd)
        elif sd == 1:
            out.append(od)
        elif od == 1:
            out.append(sd)
        else:
            raise ValueError("shapes not broadcastable: %s vs %s" % (s, o))
    return out


def gcd_value(a, b):
    """GCD 语义：整数化、取绝对值、gcd(0, 0) = 0（math.gcd 真值）。"""
    ia = int(round(float(a)))
    ib = int(round(float(b)))
    return math.gcd(abs(ia), abs(ib))


def make_data(shape, rng, lo=0, hi=2048):
    total = 1
    for x in shape:
        total *= x
    return [rng.randint(lo, hi) for _ in range(total)]


# ---------------------------------------------------------------------------
# 路径 A：索引映射实现（与工程 host tiling + kernel 的逻辑一致）
# ---------------------------------------------------------------------------


def ref_by_mapping(self_data, self_shape, other_data, other_shape):
    """按"out 线性索引 -> 输入线性索引"映射逐元素求 GCD。"""
    s4, o4 = pad4(self_shape), pad4(other_shape)
    out_shape = broadcast_shape(s4, o4)
    s_st, _ = stride_of(s4)
    o_st, _ = stride_of(o4)
    out_st, out_total = stride_of(out_shape)

    out = [0] * out_total
    for i in range(out_total):
        s_idx = 0
        o_idx = 0
        for d in range(DIM):
            coord = (i // out_st[d]) % out_shape[d]
            s_idx += (coord % s4[d]) * s_st[d]
            o_idx += (coord % o4[d]) * o_st[d]
        out[i] = gcd_value(self_data[s_idx], other_data[o_idx])
    return out, out_shape


# ---------------------------------------------------------------------------
# 路径 B：按重复展开参考实现（与 A 相互独立，用于交叉验证）
# ---------------------------------------------------------------------------


def expand_repeat(data, shape, out_shape):
    """按广播"重复"语义把 data 完全展开到 out_shape。"""
    s4 = pad4(shape)
    st, _ = stride_of(s4)

    def get(coord):
        idx = 0
        for d in range(DIM):
            c = coord[d]
            if s4[d] == 1:
                c = 0
            else:
                if c >= s4[d]:
                    raise ValueError("expand out of range: coord=%s shape=%s" % (coord, s4))
            idx += c * st[d]
        return data[idx]

    out = []
    for c0 in range(out_shape[0]):
        for c1 in range(out_shape[1]):
            for c2 in range(out_shape[2]):
                for c3 in range(out_shape[3]):
                    out.append(get((c0, c1, c2, c3)))
    return out


def ref_by_expansion(self_data, self_shape, other_data, other_shape):
    """先按广播展开 self/other 到 out_shape，再逐元素求 GCD。"""
    s4, o4 = pad4(self_shape), pad4(other_shape)
    out_shape = broadcast_shape(s4, o4)
    se = expand_repeat(self_data, s4, out_shape)
    oe = expand_repeat(other_data, o4, out_shape)
    return [gcd_value(a, b) for a, b in zip(se, oe)], out_shape


# ---------------------------------------------------------------------------
# 用例定义
# ---------------------------------------------------------------------------

# (名称, self_shape, self_data, other_shape, other_data, 期望输出)
KNOWN_CASES = [
    (
        "same shape (no broadcast)",
        [1, 1, 1, 3], [12, 18, 8],
        [1, 1, 1, 3], [12, 24, 8],
        [12, 6, 8],
    ),
    (
        "zeros",
        [1, 1, 1, 4], [0, 5, 7, 0],
        [1, 1, 1, 4], [3, 0, 7, 9],
        [3, 5, 7, 9],
    ),
    (
        "negative values (abs first)",
        [1, 1, 1, 3], [-12, 18, -8],
        [1, 1, 1, 3], [8, -12, 24],
        [4, 6, 8],
    ),
    (
        "both zero",
        [1, 1, 1, 2], [0, 0],
        [1, 1, 1, 2], [0, 0],
        [0, 0],
    ),
]

# (名称, self_shape, other_shape)
BROADCAST_CASES = [
    ("same shape 4D", [2, 3, 2, 4], [2, 3, 2, 4]),
    ("scalar [1,1,1,1]", [1, 1, 1, 1], [2, 3, 2, 4]),
    ("middle dim broadcast", [2, 3, 1, 4], [2, 3, 5, 4]),
    ("outer dim broadcast", [1, 3, 5, 4], [2, 3, 5, 4]),
    ("multi dim partial broadcast", [4, 1, 2, 1], [1, 3, 2, 6]),
    ("both scalar", [1, 1, 1, 1], [1, 1, 1, 1]),
]

RANDOM_SWEEP = 30  # 随机 shape 对数量
RANDOM_DIM_CHOICES = [1, 2, 3, 4, 5, 7, 8]


def random_broadcast_pair(rng):
    """随机生成一对可广播的 4D shape。"""
    base = [rng.choice(RANDOM_DIM_CHOICES) for _ in range(DIM)]
    other = [b if rng.random() < 0.5 else 1 for b in base]
    return base, other


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def first_diff(expect, actual):
    for i, (e, a) in enumerate(zip(expect, actual)):
        if e != a:
            return "first diff at %d: expect %r got %r" % (i, e, a)
    return "no element diff in common prefix"


def main():
    rng = random.Random(20261125)
    total = 0
    failed = 0

    def report(name, ok, detail=""):
        nonlocal total, failed
        total += 1
        if not ok:
            failed += 1
        line = "PASS  %s" % name if ok else "FAIL  %s" % name
        if detail:
            line += "  (%s)" % detail
        print(line)

    # 1) 手算已知答案
    for name, s_shape, s_data, o_shape, o_data, expect in KNOWN_CASES:
        got, out_shape = ref_by_mapping(s_data, s_shape, o_data, o_shape)
        want_shape = broadcast_shape(pad4(s_shape), pad4(o_shape))
        ok = (got == expect) and (out_shape == want_shape)
        report(name, ok, "" if ok else "expect %s got %s" % (expect, got))

    # 2) 广播组合：路径 A（索引映射） vs 路径 B（按重复展开）+ 整除性质
    for name, s_shape, o_shape in BROADCAST_CASES:
        s_data = make_data(s_shape, rng)
        o_data = make_data(o_shape, rng)
        got_a, out_shape_a = ref_by_mapping(s_data, s_shape, o_data, o_shape)
        got_b, out_shape_b = ref_by_expansion(s_data, s_shape, o_data, o_shape)

        ok = (out_shape_a == out_shape_b) and (got_a == got_b)
        # 整除性质：非零输入时，结果应整除两者且大于 0
        if ok:
            se = expand_repeat(s_data, pad4(s_shape), out_shape_a)
            oe = expand_repeat(o_data, pad4(o_shape), out_shape_a)
            for i, v in enumerate(got_a):
                a, b = se[i], oe[i]
                if a != 0 and b != 0:
                    if v <= 0 or a % v != 0 or b % v != 0:
                        ok = False
                        break
        report("broadcast: " + name, ok,
               "" if ok else ("shapeA=%s shapeB=%s %s" % (out_shape_a, out_shape_b, first_diff(got_b, got_a))))

    # 3) 随机 4D shape 对 + 随机值
    for k in range(RANDOM_SWEEP):
        s_shape, o_shape = random_broadcast_pair(rng)
        s_data = make_data(s_shape, rng)
        o_data = make_data(o_shape, rng)
        got_a, out_shape_a = ref_by_mapping(s_data, s_shape, o_data, o_shape)
        got_b, out_shape_b = ref_by_expansion(s_data, s_shape, o_data, o_shape)
        ok = (out_shape_a == out_shape_b) and (got_a == got_b)
        report("random sweep #%-2d self=%s other=%s" % (k, s_shape, o_shape),
               ok, "" if ok else ("shapeA=%s shapeB=%s %s" % (out_shape_a, out_shape_b, first_diff(got_b, got_a))))

    print("-" * 60)
    print("Total: %d cases, passed: %d, failed: %d" % (total, total - failed, failed))
    if failed:
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
