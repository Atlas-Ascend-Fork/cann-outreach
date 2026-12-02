#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 atanh 算子的输入测试数据与参考输出。

用法：
    python3 gen_test_data.py [shape] [output_dir]

默认 shape 为 (4, 3, 2, 2)，即 N4=4, N3=3, N2=2, N1=2 的 4 维 ND 张量。
生成文件：
    input_x.bin    float16 格式输入
    golden.bin      float16 格式参考输出（numpy 计算）
"""
import sys
import os
import numpy as np


def main():
    shape = (4, 3, 2, 2)
    if len(sys.argv) > 1:
        shape = tuple(int(s) for s in sys.argv[1].split(','))
        assert len(shape) == 4, "shape 必须为 4 维，如 4,3,2,2"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data"
    os.makedirs(out_dir, exist_ok=True)

    # 输入限定在 (-1, 1) 内，atanh 定义域
    x = np.random.uniform(-0.99, 0.99, size=shape).astype(np.float16)
    golden = (0.5 * np.log((1.0 + x.astype(np.float32)) /
                           (1.0 - x.astype(np.float32)))).astype(np.float16)

    x.tofile(os.path.join(out_dir, "input_x.bin"))
    golden.tofile(os.path.join(out_dir, "golden.bin"))
    print(f"shape = {shape}")
    print(f"已生成 {out_dir}/input_x.bin 和 {out_dir}/golden.bin")


if __name__ == "__main__":
    main()
