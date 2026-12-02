#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
from ml_dtypes import bfloat16

def impl(x):
    # 验算函数：逐元素 sqrt，float64 中间计算，最后一次性转回输入 dtype（约定输入 x >= 0）
    dtype = x.dtype
    return np.sqrt(x.astype(np.float64)).astype(dtype)


# kernel UT 用例，与 tests/ut/op_kernel/test_sqrt.cpp 的 kCases 一一对应：(dtype, 用例名, shape)
# 文件名约定：<dtype>_input_sqrt_<用例名>.bin、<dtype>_golden_sqrt_<用例名>.bin
CASES = [
    ("float32", "fp32_8x2048", (8, 2048)),
    ("float32", "fp32_1000", (1000,)),
    ("float16", "fp16_8x2048", (8, 2048)),
    ("float16", "fp16_1000", (1000,)),
    ("float16", "fp16_100", (100,)),
]

if __name__ == "__main__":
    # 清理bin文件
    for f in glob.glob("*.bin"):
        os.remove(f)
    
    # 从 JSON 第一个 case 获取参数
    d_type_dict = {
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
        "fp8_e4m3fn": np.uint8,
        "fp8_e5m2": np.uint8,
    }

    # 固定随机种子，保证每次生成的输入一致
    rng = np.random.default_rng(20241120)
    for d_type, case_name, shape in CASES:
        np_type = d_type_dict[d_type]

        # 生成输入数据：sqrt 的定义域为非负，覆盖 0 和多个数量级
        input_x = rng.uniform(0.0, 100.0, shape)
        flat = input_x.reshape(-1)
        for k, mag in enumerate([0.0, 1e-4, 1e-2, 1.0, 100.0, 1e4]):
            flat[k::101] = mag
        input_x = input_x.astype(np_type)

        # 计算 golden 数据
        golden = impl(input_x)

        # 保存数据到文件
        input_x.tofile(f"{d_type}_input_sqrt_{case_name}.bin")
        golden.tofile(f"{d_type}_golden_sqrt_{case_name}.bin")

        print(f"生成完成: dtype={d_type}, case={case_name}, shape={shape}")
