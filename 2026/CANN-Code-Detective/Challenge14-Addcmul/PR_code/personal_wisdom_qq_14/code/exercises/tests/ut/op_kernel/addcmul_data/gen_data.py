#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Addcmul kernel UT 的三输入与 golden（wisdom_qq 独立实现）。

用例口径：float32，(2048, 8) 共 16384 元素，三输入同形，
value = -0.5（与 test_addcmul.cpp 的 tilingData.scale 一致）。
"""
import glob
import os

import numpy as np
from ml_dtypes import bfloat16

DTYPE_MAP = {
    "float32": np.float32,
    "float16": np.float16,
    "bfloat16": bfloat16,
    "float64": np.float64,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
    "bool": np.bool_,
}

VALUE = -0.5


def golden_addcmul(base, a, b, v):
    """y = input + value * x1 * x2（逐元素）"""
    return (base + v * a * b).astype(base.dtype)


if __name__ == "__main__":
    for stale in glob.glob("*.bin"):
        os.remove(stale)

    d_type = "float32"
    np_type = DTYPE_MAP[d_type]
    n = 2048 * 8

    idx = np.arange(n)
    base = ((idx % 11 - 5) * 0.1).astype(np.float32).reshape(2048, 8)
    a = ((idx % 7 - 3) * 0.5).astype(np.float32).reshape(2048, 8)
    b = (0.5 + (idx % 5) * 0.25).astype(np.float32).reshape(2048, 8)

    g = golden_addcmul(base, a, b, VALUE)

    base.astype(np_type).tofile(f"{d_type}_input_addcmul_base.bin")
    a.astype(np_type).tofile(f"{d_type}_input_addcmul_x1.bin")
    b.astype(np_type).tofile(f"{d_type}_input_addcmul_x2.bin")
    g.astype(np_type).tofile(f"{d_type}_golden_addcmul.bin")

    print(f"gen done: dtype={d_type}, shape={base.shape}, value={VALUE}")
