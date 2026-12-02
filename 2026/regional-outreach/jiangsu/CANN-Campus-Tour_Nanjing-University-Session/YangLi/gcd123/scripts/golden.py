#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""NumPy golden implementation for gcd123.

Semantics: out = gcd(|self|, |other|), with standard 4D NumPy broadcasting.
Inputs are expected to be float16 values that represent non-negative integers.
"""

import numpy as np


def _as_int(x):
    """Mirror the device path: float16 -> float32 -> abs -> integer."""
    return np.abs(np.asarray(x, dtype=np.float32)).astype(np.int64)


def compute_golden(self_arr, other_arr):
    """Return the element-wise gcd as float16, with NumPy broadcasting."""
    a = _as_int(self_arr)
    b = _as_int(other_arr)
    g = np.gcd(a, b)
    return g.astype(np.float16)


if __name__ == "__main__":
    a = np.array([[12, 18, 0, 7]], dtype=np.float16)
    b = np.array([[8], [5], [0]], dtype=np.float16)
    print(compute_golden(a, b))
