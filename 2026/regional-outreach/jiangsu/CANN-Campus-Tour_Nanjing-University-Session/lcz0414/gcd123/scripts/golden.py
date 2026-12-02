#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
numpy 参考实现（golden）—— Gcd123 算子

语义与 Kernel（op_kernel/gcd123.cpp）一致：
  1. self / other 按标准 broadcast 对齐到公共 shape；
  2. 逐元素：0.5 向远离零方向四舍五入取整 -> 取绝对值 -> 欧几里得辗转相除求 gcd；
  3. NaN 按 0 处理，±Inf 截断到 float16 最大值 65504。

用法：
  python3 golden.py
读取 build/data/input_self.bin 与 input_other.bin，
写出 build/data/expected_out.bin（float16）。
其他脚本可直接 `from golden import gcd_broadcast` 复用参考实现。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_data import SELF_SHAPE, OTHER_SHAPE, compute_broadcast_shape  # noqa: E402


def _round_half_away_from_zero(x):
    """0.5 向远离零方向取整（与 kernel 的 +0.5/-0.5 截断一致）"""
    return np.where(x >= 0, np.floor(x + 0.5), np.floor(-x - 0.5))


def _half_to_abs_int(x):
    """float64 数组 -> |四舍五入后的整数|（int64），对应 kernel 的 HalfToAbsInt"""
    x = np.where(np.isnan(x), 0.0, x)
    result = np.abs(_round_half_away_from_zero(x))
    result = np.where(np.isinf(result), 65504, result)
    return result.astype(np.int64)


def _vectorized_gcd(a, b):
    """a、b 为非负 int64 数组，逐元素求 gcd（向量化欧几里得算法）"""
    a = a.copy()
    while np.any(b != 0):
        safe_b = np.where(b != 0, b, 1)
        a, b = b, np.where(b != 0, a % safe_b, 0)
    return a


def gcd_broadcast(self_arr, other_arr):
    """参考实现：self_arr / other_arr 为 float16 4D（shape 满足 broadcast），返回 float16 4D"""
    self_bc, other_bc = np.broadcast_arrays(self_arr, other_arr)
    si = _half_to_abs_int(self_bc.astype(np.float64))
    oi = _half_to_abs_int(other_bc.astype(np.float64))
    return _vectorized_gcd(si, oi).astype(np.float16)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.normpath(os.path.join(here, "..", "build", "data"))
    self_path = os.path.join(data_dir, "input_self.bin")
    other_path = os.path.join(data_dir, "input_other.bin")
    exp_path = os.path.join(data_dir, "expected_out.bin")

    self_arr = np.fromfile(self_path, dtype=np.float16).reshape(SELF_SHAPE)
    other_arr = np.fromfile(other_path, dtype=np.float16).reshape(OTHER_SHAPE)

    expected = gcd_broadcast(self_arr, other_arr)
    expected.tofile(exp_path)

    bc = compute_broadcast_shape(SELF_SHAPE, OTHER_SHAPE)
    print(f"expected shape {bc} -> {exp_path} ({os.path.getsize(exp_path)} bytes)")


if __name__ == "__main__":
    main()
