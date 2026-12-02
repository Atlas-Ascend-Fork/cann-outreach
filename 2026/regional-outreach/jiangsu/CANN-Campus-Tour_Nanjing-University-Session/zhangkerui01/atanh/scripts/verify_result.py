#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子结果校验脚本

将算子实际输出 output.bin（float16 二进制）与期望输出 golden.bin（float32 二进制）
逐元素对比，判断精度误差是否满足要求。

用法：
    python3 verify_result.py <input.bin> <golden.bin> <output.bin>
        input.bin  - gen_input_data.py 生成的输入数据（float16）
        golden.bin - gen_input_data.py 生成的期望输出（float32）
        output.bin - 算子运行后导出的实际输出（float16）
"""

import sys
import numpy as np

# 允许的绝对误差上限（float16 精度下 0.5*ln((1+x)/(1-x)) 的合理容差）
RTOL = 1e-3
ATOL = 1e-3


def verify(input_path, golden_path, output_path):
    x = np.fromfile(input_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float32)
    output = np.fromfile(output_path, dtype=np.float16)

    if golden.size != output.size:
        print(f"ERROR: size mismatch: golden={golden.size}, output={output.size}")
        return 1

    output_f32 = output.astype(np.float32)
    diff = np.abs(output_f32 - golden)
    ok = np.isclose(output_f32, golden, rtol=RTOL, atol=ATOL)
    max_diff = diff.max() if diff.size else 0.0

    print(f"total elements : {output.size}")
    print(f"max abs diff   : {max_diff:.6e}")
    print(f"pass elements  : {ok.sum()}/{output.size}")

    if ok.all():
        print("RESULT: PASS")
        return 0
    else:
        bad = np.where(~ok)[0][:10]
        print(f"RESULT: FAIL, first mismatch indices: {bad.tolist()}")
        return 1


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    sys.exit(verify(sys.argv[1], sys.argv[2], sys.argv[3]))
