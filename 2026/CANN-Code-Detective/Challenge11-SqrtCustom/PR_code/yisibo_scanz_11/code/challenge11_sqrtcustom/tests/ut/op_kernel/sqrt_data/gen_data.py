#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Sqrt kernel UT 测试数据生成
# 与 tests/ut/op_kernel/test_sqrt.cpp 的 MakeInputValue 完全一致：
#   v = 0.25 + 0.25*((i*7919)%64)，i%97==0 → 0.0，i%131==0 → 65504.0，i%149==0 → 6.103515625e-05
# 取值全部为 fp16/fp32 精确可表示数，golden 用 float64 sqrt 后转回输入 dtype。
# 生成 float32/float16 两套 input + golden，供 compare_data.py 与 kernel UT 输出 bin 比对。

import os
import glob
import numpy as np


def impl(x):
    # 逐元素 sqrt；float64 往返对 float16/float32 无损，最后转回输入 dtype
    dtype = x.dtype
    return np.sqrt(x.astype(np.float64)).astype(dtype)


def make_input(num):
    i = np.arange(num, dtype=np.int64)
    v = 0.25 + 0.25 * ((i * 7919) % 64)
    v = v.astype(np.float64)
    v[i % 97 == 0] = 0.0
    v[i % 131 == 0] = 65504.0
    v[i % 149 == 0] = 6.103515625e-05  # fp16 最小正规数
    return v


if __name__ == "__main__":
    # 清理 bin 文件
    for f in glob.glob("*.bin"):
        os.remove(f)

    num = 8 * 2048  # 16384（题面 shape）

    for d_type, np_type in (("float32", np.float32), ("float16", np.float16)):
        input_x = make_input(num).astype(np_type)
        golden = impl(input_x)

        input_x.tofile(f"{d_type}_input_sqrt_x.bin")
        golden.tofile(f"{d_type}_golden_sqrt.bin")
        print(f"生成完成: dtype={d_type} N={num} "
              f"min={input_x.min()} max={input_x.max()} zeros={int((input_x == 0).sum())}")
