#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子的 numpy 参考实现（与 kernel 语义逐项对齐）。

语义约定（与 op_kernel/gcd123.cpp 一致）：
  1. float16 -> int32：向零截断（3.9 -> 3，-3.9 -> -3）
  2. 求 gcd 前先取绝对值：gcd(0, x) = |x|，gcd(0, 0) = 0
  3. NaN / Inf / 超出 int32 范围的值按 0 参与计算
  4. 结果按 float16 写回
  5. 形状：self / other 需满足 numpy broadcast 规则，输出形状为 broadcast 后的形状
"""
import numpy as np

INT32_MIN = -2147483648.0
INT32_MAX = 2147483648.0


def _to_int32(arr: np.ndarray) -> np.ndarray:
    """float16/float32 -> int32，向零截断；NaN/Inf/越界按 0 处理。"""
    f = arr.astype(np.float32)
    ok = np.isfinite(f) & (f > INT32_MIN) & (f < INT32_MAX)
    out = np.zeros(f.shape, dtype=np.int32)
    out[ok] = np.trunc(f[ok]).astype(np.int32)
    return out


def _gcd_int32(a: int, b: int) -> int:
    a, b = abs(int(a)), abs(int(b))
    while b:
        a, b = b, a % b
    return a


def gcd123_ref(self_np: np.ndarray, other_np: np.ndarray) -> np.ndarray:
    """
    计算 out = gcd123(self, other)，输入须为 float16，形状满足 broadcast 关系。
    """
    self_np = np.asarray(self_np, dtype=np.float16)
    other_np = np.asarray(other_np, dtype=np.float16)

    # broadcast 合法性检查（与 InferShape 的规则一致）
    try:
        out_shape = np.broadcast_shapes(self_np.shape, other_np.shape)
    except ValueError as err:
        raise ValueError(f"self{self_np.shape} 与 other{other_np.shape} 不满足 broadcast 关系") from err

    ia = _to_int32(np.broadcast_to(self_np, out_shape))
    ib = _to_int32(np.broadcast_to(other_np, out_shape))

    vec_gcd = np.frompyfunc(_gcd_int32, 2, 1)
    out_int = vec_gcd(ia, ib).astype(np.int32)
    return out_int.astype(np.float16)


if __name__ == "__main__":
    s = np.array([[4.0, 9.0, 0.0, 7.5]], dtype=np.float16)      # [1,4]
    o = np.array([[6.0], [12.0], [-3.0]], dtype=np.float16)      # [3,1]
    print("self :", s.shape, s)
    print("other:", o.shape, o)
    print("out  :", gcd123_ref(s, o).shape)
    print(gcd123_ref(s, o))
