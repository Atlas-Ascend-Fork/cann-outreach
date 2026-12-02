#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 InplaceRsqrt 算子的测试输入与期望输出。

用法:
    python3 gen_data.py [N4 N3 N2 N1] [输出目录]

在 <输出目录>/input/input_x.bin 写入 float16 原始数据（正数，sqrt 定义域内），
在 <输出目录>/output/expected_z.bin 写入 numpy 计算的 1/sqrt(x) 期望结果。
"""
import os
import sys
import numpy as np


def main():
    # 默认形状 [8, 4, 2, 128]，可通过命令行覆盖
    n4 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n3 = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    n2 = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    n1 = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    out_dir = sys.argv[5] if len(sys.argv) > 5 else "."

    total = n4 * n3 * n2 * n1
    rng = np.random.default_rng(42)
    # sqrt 定义域内取正数，混入特殊值验证边界行为
    x = rng.uniform(0.0001, 10.0, size=total).astype(np.float16)
    x[0] = np.float16(1.0)
    if total > 1:
        x[1] = np.float16(0.5)

    expected = (np.float32(1.0) / np.sqrt(x.astype(np.float32))).astype(np.float16)

    input_dir = os.path.join(out_dir, "input")
    output_dir = os.path.join(out_dir, "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    x.tofile(os.path.join(input_dir, "input_x.bin"))
    expected.tofile(os.path.join(output_dir, "expected_z.bin"))
    print(f"[gen_data] shape=[{n4},{n3},{n2},{n1}] total={total} "
          f"input={os.path.join(input_dir, 'input_x.bin')}")


if __name__ == "__main__":
    main()
