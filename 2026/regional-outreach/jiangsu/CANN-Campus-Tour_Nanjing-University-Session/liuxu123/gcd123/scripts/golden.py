#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reference (golden) implementation of the gcd123 operator.

Semantics mirror the AscendC kernel:
    out[i] = gcd(round(|self[i]|), round(|other[i]|))
with right-aligned 4-D ND broadcast. NaN -> 0, +/-Inf -> 65504.
"""
import numpy as np


def broadcast_shape(shape_a, shape_b):
    """Return the broadcast result of two 4-D shapes."""
    if len(shape_a) != 4 or len(shape_b) != 4:
        raise ValueError("gcd123 only accepts 4-D shapes")
    out = []
    for a, b in zip(shape_a, shape_b):
        if a < 0 or b < 0:
            raise ValueError("dynamic dimensions are not supported")
        if a == b:
            out.append(a)
        elif a == 1:
            out.append(b)
        elif b == 1:
            out.append(a)
        else:
            raise ValueError(
                "shapes are not broadcastable: %s vs %s" % (shape_a, shape_b)
            )
    return out


def gcd_int(a, b):
    """Euclidean GCD on non-negative integers."""
    a, b = abs(int(a)), abs(int(b))
    while b != 0:
        a, b = b, a % b
    return a


def _to_abs_int(arr):
    """float16/np array -> non-negative integer array, matching the kernel."""
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=65504.0, neginf=65504.0)
    mag = np.abs(arr)
    return np.floor(mag + 0.5).astype(np.int64)


def golden(self_arr, other_arr):
    """Compute the float16 golden output for two broadcastable arrays."""
    self_arr = np.asarray(self_arr, dtype=np.float16)
    other_arr = np.asarray(other_arr, dtype=np.float16)
    out_shape = broadcast_shape(list(self_arr.shape), list(other_arr.shape))

    self_b = np.broadcast_to(self_arr, out_shape)
    other_b = np.broadcast_to(other_arr, out_shape)
    a = _to_abs_int(self_b)
    b = _to_abs_int(other_b)

    out = np.zeros(out_shape, dtype=np.int64)
    # np.gcd is available in numpy >= 1.15; loop fallback for older versions.
    if hasattr(np, "gcd"):
        out[:] = np.gcd(a, b)
    else:
        it = np.nditer(out, flags=["multi_index"], op_flags=["writeonly"])
        for cell in it:
            cell[...] = gcd_int(a[it.multi_index], b[it.multi_index])
    return out.astype(np.float16)
