#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
golden.py —— Gcd123 算子的 numpy 参考实现（CPU 侧）。

语义与 op_kernel/gcd123.cpp 严格镜像：
    out[i] = gcd(round|self[i]|, round|other[i]|)
  - round：0.5 远离零方向舍入（等价于 C++ 的 static_cast<int32> 截断）；
  - NaN  -> 0；  +/-Inf -> 65504（float16 最大值）。
输入输出均为 float16，用于生成 golden 数据与校验 NPU 输出。
"""
import numpy as np

HALF_MAX = 65504


def half_to_abs_int(x):
    """float16 数组 -> |round(value)|（uint64）。对 NaN/Inf 保持健壮。"""
    f = np.asarray(x, dtype=np.float64)
    f = np.where(np.isnan(f), 0.0, f)
    f = np.where(~np.isfinite(f), HALF_MAX, f)
    f = np.clip(f, -HALF_MAX, HALF_MAX)
    rounded = np.where(f >= 0, np.floor(f + 0.5), np.ceil(f - 0.5))
    r = np.abs(rounded).astype(np.uint64)
    return np.minimum(r, HALF_MAX)


def _euclid(a, b):
    while b != 0:
        a, b = b, a % b
    return a


def gcd123_reference(self_t, other_t):
    """逐元素 GCD（支持 numpy broadcast）。

    参数：self_t / other_t —— float16 数组，形状需满足 broadcast 关系。
    返回：broadcast 形状下的 float16 结果数组。
    """
    a = half_to_abs_int(self_t)
    b = half_to_abs_int(other_t)
    a, b = np.broadcast_arrays(a, b)
    g = np.vectorize(_euclid, otypes=[np.uint64])(a, b)
    return g.astype(np.float16)
