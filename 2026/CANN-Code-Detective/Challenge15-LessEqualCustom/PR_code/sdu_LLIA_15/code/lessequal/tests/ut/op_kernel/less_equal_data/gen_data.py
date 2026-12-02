#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
from ml_dtypes import bfloat16

def impl(x1, x2):
    # 逐元素比较：y = (x1 <= x2)，输出 bool
    # float64 中间计算，避免 fp16 精度差异影响比较结果
    return np.less_equal(x1.astype(np.float64), x2.astype(np.float64))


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

    # 生成输入数据：与 test_less_equal.cpp 完全一致的模式
    n = 8 * 2048
    idx = np.arange(n)
    x1 = ((idx % 16).astype(np.int64) - 8) * 0.25
    x2 = ((idx % 6).astype(np.int64) - 3) * 0.5
    x1 = x1.astype(d_type_dict["float32"])
    x2 = x2.astype(d_type_dict["float32"])

    # 计算 golden 数据（bool，1 字节/元素）
    golden = impl(x1, x2)

    # 保存数据到文件
    x1.astype(d_type_dict["float32"]).tofile(f"{d_type}_input_less_equal_x1.bin")
    x2.astype(d_type_dict["float32"]).tofile(f"{d_type}_input_less_equal_x2.bin")
    if golden is not None:
        if isinstance(golden, (list, tuple)):
            with open("bool_golden_less_equal.bin", "wb") as _f:
                for _g in golden:
                    _g.astype(np.bool_).tofile(_f)
        else:
            golden.astype(np.bool_).tofile("bool_golden_less_equal.bin")

    print(f"生成完成: dtype={d_type}, golden dtype=bool")
