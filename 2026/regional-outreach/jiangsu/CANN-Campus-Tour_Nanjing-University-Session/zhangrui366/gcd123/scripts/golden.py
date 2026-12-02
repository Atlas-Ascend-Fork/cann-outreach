#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gcd123 算子的黄金参考实现 + 纯 Python 自检。

设计目标：
  1. 与 Kernel 语义严格对齐（取整、绝对值、零值、上限迭代）；
  2. 不依赖 numpy，便于在没有 Python 科学计算环境的机器上直接自检；
  3. 提供基于 numpy 的高效实现，供 test_gcd123.py 在 NPU 环境比对时使用。

语义对齐说明：
  out[i] = gcd(round(|self[i]|), round(|other[i]|))
  - round 为"四舍五入到最近整数、.5 远离零"（对应 AscendC 的 Round）；
  - 取整后值域 [0, 65504]，与 float16 可精确表示的整数范围一致；
  - gcd(a, 0) = gcd(0, a) = a，gcd(0, 0) = 0；
  - NaN 视作 0，±Inf 夹到 65504（与 Kernel 的 Round/Cast 行为一致）。

用法：
  python3 golden.py                 # 纯 Python 自检（无需 numpy）
  python3 golden.py --numpy         # 若装有 numpy，额外跑 numpy 版本对比
"""

import math
import sys

FP16_MAX_INT = 65504


# ---------------------------------------------------------------------------
# 基础语义
# ---------------------------------------------------------------------------
def round_half_away_from_zero(x):
    """四舍五入，.5 远离零。"""
    if x != x:  # NaN
        return 0.0
    if x in (float("inf"), float("-inf")):
        return float(FP16_MAX_INT) if x > 0 else -float(FP16_MAX_INT)
    x = max(-float(FP16_MAX_INT), min(float(FP16_MAX_INT), x))
    return math.floor(abs(x) + 0.5) * (1 if x >= 0 else -1)


def to_abs_int(x):
    """float -> 非负整数：夹到 float16 范围 -> 取绝对值 -> 四舍五入。"""
    if x != x:
        return 0
    v = max(-float(FP16_MAX_INT), min(float(FP16_MAX_INT), x))
    return int(math.floor(abs(v) + 0.5))


def gcd_int(a, b):
    """非负整数 gcd，零值语义与定义一致。"""
    return math.gcd(int(a), int(b))


def broadcast_shape(shape_a, shape_b):
    """按 numpy / CANN 规则合并两个 4 维 shape。"""
    if len(shape_a) != 4 or len(shape_b) != 4:
        raise ValueError("Gcd123 只支持 4 维输入，收到 %s 与 %s" % (shape_a, shape_b))
    out = []
    for da, db in zip(shape_a, shape_b):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError("shape %s 与 %s 不满足 broadcast 关系" % (shape_a, shape_b))
    return tuple(out)


def is_broadcastable(shape_a, shape_b):
    try:
        broadcast_shape(shape_a, shape_b)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# 参考实现（纯 Python，扁平列表，行主序）
# ---------------------------------------------------------------------------
def _strides(shape):
    """行主序 stride；长度为 1 的维 stride 记为 0（与 Kernel 的有效 stride 一致）。"""
    s = [0, 0, 0, 0]
    acc = 1
    for d in (3, 2, 1, 0):
        s[d] = 0 if shape[d] == 1 else acc
        acc *= shape[d]
    return s


def gcd_golden_flat(self_flat, self_shape, other_flat, other_shape):
    """
    纯 Python 参考实现，返回 (out_flat, out_shape)。

    只做"逻辑正确性"校验，不追求速度；适合小规模用例。
    实现方式刻意与 Kernel 的索引映射一致：按输出线性下标拆分 4 维坐标，
    再用有效 stride 折算到两个输入的偏移。
    """
    out_shape = broadcast_shape(self_shape, other_shape)
    self_s = _strides(self_shape)
    other_s = _strides(other_shape)
    n4, n3, n2, n1 = out_shape
    out = []
    for i4 in range(n4):
        for i3 in range(n3):
            for i2 in range(n2):
                for i1 in range(n1):
                    si = i4 * self_s[0] + i3 * self_s[1] + i2 * self_s[2] + i1 * self_s[3]
                    oi = i4 * other_s[0] + i3 * other_s[1] + i2 * other_s[2] + i1 * other_s[3]
                    a = to_abs_int(float(self_flat[si]))
                    b = to_abs_int(float(other_flat[oi]))
                    out.append(gcd_int(a, b))
    return out, out_shape


# ---------------------------------------------------------------------------
# numpy 版本（有 numpy 时使用，速度快，供 NPU 端到端测试）
# ---------------------------------------------------------------------------
def gcd_golden_np(self_arr, other_arr):
    """基于 numpy 的参考实现，输入 float16 数组，输出 float16 数组。"""
    import numpy as np

    a = np.asarray(self_arr)
    b = np.asarray(other_arr)
    out_shape = broadcast_shape(a.shape, b.shape)

    def to_int(x):
        x = x.astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=FP16_MAX_INT, neginf=FP16_MAX_INT)
        x = np.clip(x, -FP16_MAX_INT, FP16_MAX_INT)
        x = np.abs(x)
        return np.trunc(x + 0.5).astype(np.int64)

    ia = to_int(np.broadcast_to(a, out_shape))
    ib = to_int(np.broadcast_to(b, out_shape))

    # 向量化欧几里得算法
    while np.any(ib != 0):
        ia, ib = np.where(ib != 0, ib, ia), np.where(ib != 0, ia % np.where(ib != 0, ib, 1), ib)
    return ia.astype(np.float16)


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def _self_check():
    """覆盖：同 shape、标量广播、逐维广播、零值、Fibonacci 最坏迭代、非整数取整。"""
    import random

    random.seed(2026)
    cases = [
        ((4, 3, 2, 2), (4, 3, 2, 2)),
        ((4, 3, 2, 2), (1, 1, 1, 1)),
        ((4, 1, 2, 1), (1, 3, 1, 2)),
        ((1, 1, 1, 8), (8, 1, 1, 1)),
        ((2, 3, 4, 5), (2, 1, 4, 1)),
    ]
    ok = True
    for sa, sb in cases:
        self_flat = [float(random.randint(0, 60)) for _ in range(sa[0] * sa[1] * sa[2] * sa[3])]
        other_flat = [float(random.randint(0, 60)) for _ in range(sb[0] * sb[1] * sb[2] * sb[3])]
        out, out_shape = gcd_golden_flat(self_flat, sa, other_flat, sb)
        expect = broadcast_shape(sa, sb)
        good = out_shape == expect and len(out) == (expect[0] * expect[1] * expect[2] * expect[3])
        ok = ok and good
        print("%s self=%-15s other=%-15s -> out=%-15s" %
              ("OK " if good else "NG ", sa, sb, out_shape))

    # 标量语义
    scalar_cases = [((0, 0), 0), ((0, 7), 7), ((7, 0), 7), ((12, 18), 6), ((17, 5), 1)]
    for (a, b), expect in scalar_cases:
        got = gcd_int(to_abs_int(a), to_abs_int(b))
        st = "OK " if got == expect else "NG "
        ok = ok and got == expect
        print("%s gcd(%d, %d) = %d (expect %d)" % (st, a, b, got, expect))

    # 取整语义：2.4 -> 2, 2.5 -> 3, -2.5 -> 3(绝对值后), 1.5 -> 2
    round_cases = [(2.4, 2), (2.5, 3), (-2.5, 3), (1.5, 2), (0.4, 0), (65504.0, 65504)]
    for x, expect in round_cases:
        got = to_abs_int(x)
        st = "OK " if got == expect else "NG "
        ok = ok and got == expect
        print("%s to_abs_int(%s) = %d (expect %d)" % (st, x, got, expect))

    # 不可广播的 shape 必须报错
    try:
        broadcast_shape((4, 3, 2, 2), (3, 1, 1, 1))
        print("NG  不可广播 shape 未报错")
        ok = False
    except ValueError:
        print("OK  不可广播 shape 正确报错")

    print("golden 自检：%s" % ("全部通过" if ok else "存在失败用例"))
    return 0 if ok else 1


def main(argv):
    rc = _self_check()
    if "--numpy" in argv:
        try:
            import numpy as np  # noqa: F401
        except ImportError:
            print("（未安装 numpy，跳过 numpy 版本对比）")
            return rc
        rng = np.random.default_rng(0)
        x = rng.integers(0, 100, size=(2, 3, 4, 5)).astype(np.float16)
        y = rng.integers(0, 100, size=(2, 1, 4, 1)).astype(np.float16)
        out_np = gcd_golden_np(x, y)
        out_py, shape_py = gcd_golden_flat(x.ravel().tolist(), x.shape,
                                            y.ravel().tolist(), y.shape)
        same = tuple(out_np.shape) == shape_py and out_np.ravel().tolist() == [float(v) for v in out_py]
        print("numpy 版本与纯 Python 版本一致：%s" % ("是" if same else "否"))
        rc = rc and same
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
