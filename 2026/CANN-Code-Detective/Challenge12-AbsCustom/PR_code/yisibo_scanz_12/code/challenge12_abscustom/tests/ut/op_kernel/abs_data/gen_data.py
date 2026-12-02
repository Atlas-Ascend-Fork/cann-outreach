#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
try:
    from ml_dtypes import bfloat16
except ImportError:
    bfloat16 = None  # bfloat16 非本题测试 dtype，缺依赖时不阻塞 float32 数据生成

def impl(x):
    # 验算函数：逐元素 abs，float64 中间计算，最后一次性转回输入 dtype
    dtype = x.dtype
    return np.abs(x.astype(np.float64)).astype(dtype)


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
    
    # 生成输入数据：正负混合 + 0 + 极小值/边界点，确保 Abs 的符号语义被验证（golden != input）
    rng = np.random.default_rng(20261120)
    input_x = rng.uniform(-1.0, 1.0, size=(8, 2048)).astype(d_type_dict["float32"])
    flat = input_x.reshape(-1)
    # 注入边界点：0、±最小正规数、±非规格化小值、±1
    flat[0] = np.float32(0.0)
    tiny = np.float32(np.finfo(np.float32).tiny)  # 最小正规数 ~1.18e-38
    flat[1] = tiny
    flat[2] = -tiny
    denorm = np.float32(1e-30)  # 非规格化小值
    flat[3] = denorm
    flat[4] = -denorm
    flat[5] = np.float32(1.0)
    flat[6] = np.float32(-1.0)
    input_x = flat.reshape(8, 2048)

    # 计算 golden 数据
    golden = impl(input_x)

    # 自检：输入必须含负值且 golden 与 input 不同，否则 Abs 符号语义未被覆盖
    assert np.any(input_x < 0), "test data must contain negative values"
    assert not np.array_equal(golden, input_x), "golden must differ from input for Abs"
    
    # 保存数据到文件
    input_x.astype(d_type_dict["float32"]).tofile(f"{d_type}_input_abs_x.bin")
    if golden is not None:
        if isinstance(golden, (list, tuple)):
            with open("float32_golden_abs.bin", "wb") as _f:
                for _g in golden:
                    _g.astype(d_type_dict["float32"]).tofile(_f)
        else:
            golden.astype(d_type_dict["float32"]).tofile("float32_golden_abs.bin")
    
    print(f"生成完成: dtype={d_type}")
