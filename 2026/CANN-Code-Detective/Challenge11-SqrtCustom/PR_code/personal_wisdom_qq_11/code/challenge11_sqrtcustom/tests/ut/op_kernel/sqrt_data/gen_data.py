#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Sqrt kernel UT 的输入与 golden（wisdom_qq 独立实现）。

用例口径：float32，(4, 4096)，值域 [0.25, 4.1875] 的周期序列 + 两个特殊点
（0、1），float64 往返保证 sqrt 精度无损。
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


def golden_sqrt(x):
    """逐元素开方：先升到 float64 再开方，最后转回原 dtype。"""
    return np.sqrt(x.astype(np.float64)).astype(x.dtype)


if __name__ == "__main__":
    for stale in glob.glob("*.bin"):
        os.remove(stale)

    d_type = "float32"
    np_type = DTYPE_MAP[d_type]

    x = np.empty((4, 4096), dtype=np.float32)
    flat = x.reshape(-1)
    flat[:] = 0.25 + (np.arange(flat.size) % 32).astype(np.float32) * 0.125
    flat[0] = 0.0        # 边界：sqrt(0)=0
    flat[1] = 1.0        # 边界：sqrt(1)=1

    g = golden_sqrt(x)

    x.astype(np_type).tofile(f"{d_type}_input_sqrt_x.bin")
    g.astype(np_type).tofile(f"{d_type}_golden_sqrt.bin")

    print(f"gen done: dtype={d_type}, shape={x.shape}")
