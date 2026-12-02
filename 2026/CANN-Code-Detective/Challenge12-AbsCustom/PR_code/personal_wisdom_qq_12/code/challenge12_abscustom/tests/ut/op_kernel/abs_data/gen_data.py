#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Abs kernel UT 的输入与 golden（wisdom_qq 独立实现）。

用例口径：float32，(2048, 8) 共 16384 元素，(i%9-4)*0.5 覆盖 [-2, 2] 正负与零。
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


def golden_abs(x):
    return np.abs(x)


if __name__ == "__main__":
    for stale in glob.glob("*.bin"):
        os.remove(stale)

    d_type = "float32"
    np_type = DTYPE_MAP[d_type]

    x = np.empty((2048, 8), dtype=np.float32)
    flat = x.reshape(-1)
    flat[:] = (np.arange(flat.size) % 9 - 4).astype(np.float32) * 0.5
    flat[0] = 0.0           # +0
    flat[1] = -0.0          # -0（abs 后应为 +0）

    g = golden_abs(x)

    x.astype(np_type).tofile(f"{d_type}_input_abs_x.bin")
    g.astype(np_type).tofile(f"{d_type}_golden_abs.bin")

    print(f"gen done: dtype={d_type}, shape={x.shape}")
