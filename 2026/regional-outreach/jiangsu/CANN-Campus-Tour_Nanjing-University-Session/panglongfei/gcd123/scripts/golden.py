#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
golden.py — numpy reference implementation of the Gcd123 operator.

The operator computes, element-wise over a 4D broadcast:

    out[i] = gcd(round(|self[i]|), round(|other[i]|))

GCD is an integer operation, so each float16 value is converted to its
absolute value, rounded to the nearest integer (round half up, matching the
kernel's `static_cast<uint64_t>(mag + 0.5f)`), and the Euclidean algorithm is
applied. Zeros are handled naturally: gcd(0, a) == gcd(a, 0) == |a|,
gcd(0, 0) == 0.

This module only provides `compute_golden`; the data generator
(gen_data.py) and the NPU verification driver (test_gcd123.py) import it.
"""
import numpy as np


def _vec_gcd(a, b):
    """Vectorized Euclidean GCD for two uint64 arrays of the same shape.

    Iteratively applies (a, b) -> (b, a % b) on the elements where b != 0.
    Terminates because every step strictly decreases the pair lexicographically
    while b > 0.
    """
    a = a.astype(np.uint64).copy()
    b = b.astype(np.uint64).copy()
    while True:
        mask = b != 0
        if not mask.any():
            break
        r = a[mask] % b[mask]
        a[mask] = b[mask]
        b[mask] = r
    return a


def compute_golden(self_arr, other_arr):
    """Reference output of the gcd123 operator.

    Args:
        self_arr:  numpy array (float16), shape == broadcast shape.
        other_arr: numpy array (float16), shape == broadcast shape.
                   Both must already be expanded to the common broadcast shape.

    Returns:
        numpy array (float16) with the same shape, the element-wise GCD.
    """
    self_arr = np.asarray(self_arr, dtype=np.float16)
    other_arr = np.asarray(other_arr, dtype=np.float16)
    if self_arr.shape != other_arr.shape:
        raise ValueError(
            "self_arr and other_arr must already be broadcast to the same "
            "shape: {} vs {}".format(self_arr.shape, other_arr.shape))

    a = np.abs(self_arr).astype(np.float64)
    b = np.abs(other_arr).astype(np.float64)

    # Round half up (away from zero) for the non-negative magnitude, matching
    # the kernel. The test data is integer-valued, so this is exact.
    a = np.floor(a + 0.5).astype(np.uint64)
    b = np.floor(b + 0.5).astype(np.uint64)

    g = _vec_gcd(a, b)
    return g.astype(np.float16)
