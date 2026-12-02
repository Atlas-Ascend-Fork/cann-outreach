#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
from ml_dtypes import bfloat16

# 与 tests/ut/op_kernel/test_sqrt.cpp 中的 InputValue 保持一致：
# x[i] = 0.25 * (i % 97)，取值 0.00 ~ 24.00，全部可被 float16 精确表示。
TOTAL = 8 * 2048


def make_input():
    idx = np.arange(TOTAL, dtype=np.int64) % 97
    return (0.25 * idx).astype(np.float32)


def impl(x):
    # 验算函数：逐元素 sqrt，float64 中间计算，最后一次性转回输入 dtype（约定输入 x >= 0）
    dtype = x.dtype
    return np.sqrt(x.astype(np.float64)).astype(dtype)


if __name__ == "__main__":
    # 清理bin文件
    for f in glob.glob("*.bin"):
        os.remove(f)

    input_x = make_input()

    for d_type, np_type in (("float32", np.float32), ("float16", np.float16)):
        data = input_x.astype(np_type)
        golden = impl(data)
        data.tofile(f"{d_type}_input_sqrt_x.bin")
        golden.tofile(f"{d_type}_golden_sqrt.bin")
        print(f"生成完成: dtype={d_type}, count={data.size}, "
              f"min={data.min()}, max={data.max()}")
