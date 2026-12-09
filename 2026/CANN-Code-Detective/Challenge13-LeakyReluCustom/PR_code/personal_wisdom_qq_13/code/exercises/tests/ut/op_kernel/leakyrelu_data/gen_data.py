#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 LeakyReLU kernel UT 的输入与 golden（wisdom_qq 独立实现）。

用例口径：float32，(2048, 8) 共 16384 元素，(i%16-8)*0.25 覆盖 [-2, 1.75]，
斜率取 0.2（与 test_leakyrelu.cpp 的 tilingData.slope 一致）。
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

SLOPE = 0.2


def golden_leakyrelu(x, alpha):
    """y = x            (x >= 0)
       y = alpha * x    (x <  0)"""
    return np.where(x >= 0, x, alpha * x).astype(x.dtype)


if __name__ == "__main__":
    for stale in glob.glob("*.bin"):
        os.remove(stale)

    d_type = "float32"
    np_type = DTYPE_MAP[d_type]

    x = np.empty((2048, 8), dtype=np.float32)
    flat = x.reshape(-1)
    flat[:] = (np.arange(flat.size) % 16 - 8).astype(np.float32) * 0.25
    flat[0] = -1e-6      # 深负半轴边界
    flat[1] = 0.0        # 分段点

    g = golden_leakyrelu(x, SLOPE)

    x.astype(np_type).tofile(f"{d_type}_input_leakyrelu_x.bin")
    g.astype(np_type).tofile(f"{d_type}_golden_leakyrelu.bin")

    print(f"gen done: dtype={d_type}, shape={x.shape}, slope={SLOPE}")
