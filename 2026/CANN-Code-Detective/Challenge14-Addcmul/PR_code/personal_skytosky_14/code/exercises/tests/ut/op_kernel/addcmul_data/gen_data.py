#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
from ml_dtypes import bfloat16

VALUE = 1.0  # 属性 value，与 test_addcmul.cpp 中保持一致

def impl(input_, x1, x2, value):
    # y = input + value * x1 * x2
    # float64 中间计算，最后一次性转回输入 dtype
    dtype = input_.dtype
    in64 = input_.astype(np.float64)
    a64 = x1.astype(np.float64)
    b64 = x2.astype(np.float64)
    y = in64 + np.float64(value) * a64 * b64
    return y.astype(dtype)


if __name__ == "__main__":
    # 清理bin文件
    for f in glob.glob("*.bin"):
        os.remove(f)

    # 从 JSON 第一个 case 获取参数
    d_type = "float32"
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
    np_type = d_type_dict[d_type]

    # 生成输入数据：与 test_addcmul.cpp 完全一致的三输入模式
    #   input = (i % 8 - 4) * 0.5
    #   x1    = (i % 16 - 8) * 0.25
    #   x2    = (i % 4) * 1.0
    input_in = ((np.arange(8 * 2048) % 8).astype(np.int64) - 4) * 0.5
    input_x1 = ((np.arange(8 * 2048) % 16).astype(np.int64) - 8) * 0.25
    input_x2 = (np.arange(8 * 2048) % 4).astype(np.int64) * 1.0
    input_in = input_in.astype(d_type_dict["float32"])
    input_x1 = input_x1.astype(d_type_dict["float32"])
    input_x2 = input_x2.astype(d_type_dict["float32"])

    # 计算 golden 数据
    golden = impl(input_in, input_x1, input_x2, VALUE)

    # 保存数据到文件
    input_in.astype(d_type_dict["float32"]).tofile(f"{d_type}_input_addcmul_input.bin")
    input_x1.astype(d_type_dict["float32"]).tofile(f"{d_type}_input_addcmul_x1.bin")
    input_x2.astype(d_type_dict["float32"]).tofile(f"{d_type}_input_addcmul_x2.bin")
    if golden is not None:
        if isinstance(golden, (list, tuple)):
            with open("float32_golden_addcmul.bin", "wb") as _f:
                for _g in golden:
                    _g.astype(d_type_dict["float32"]).tofile(_f)
        else:
            golden.astype(d_type_dict["float32"]).tofile("float32_golden_addcmul.bin")

    print(f"生成完成: dtype={d_type}, value={VALUE}")
