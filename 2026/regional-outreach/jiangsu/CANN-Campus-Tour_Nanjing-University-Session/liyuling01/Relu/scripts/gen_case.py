#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 自定义算子测试数据生成脚本

生成：
  input_x.bin  : float16 随机输入，4 维 Shape [N4, N3, N2, N1]
  golden_y.bin : 依据 y = max(x, 0) 生成的参考输出（golden 数据）

用法：
  python3 gen_case.py                       # 默认 Shape (2, 3, 32, 32)
  python3 gen_case.py --shape 1 2 4 8      # 自定义 4 维 Shape
"""
import argparse
import os

import numpy as np


def gen_golden_data(shape, out_dir):
    # ND 格式，float16 类型，4 维 Shape [N4, N3, N2, N1]
    input_x = np.random.uniform(-10.0, 10.0, size=shape).astype(np.float16)

    # CPU/Numpy 参考实现：y = max(x, 0)，生成 Golden 验证数据
    golden_y = np.maximum(input_x, np.float16(0.0)).astype(np.float16)

    input_x.tofile(os.path.join(out_dir, "input_x.bin"))
    golden_y.tofile(os.path.join(out_dir, "golden_y.bin"))
    print(f"[OK] 测试数据生成成功: Shape={list(shape)}, dtype=float16, 格式=ND")
    print(f"     {os.path.join(out_dir, 'input_x.bin')}")
    print(f"     {os.path.join(out_dir, 'golden_y.bin')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Relu 算子测试数据生成")
    parser.add_argument("--shape", type=int, nargs=4, default=[2, 3, 32, 32],
                        metavar=("N4", "N3", "N2", "N1"), help="4 维输入 Shape")
    parser.add_argument("--out", type=str, default="./data", help="数据输出目录")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    gen_golden_data(tuple(args.shape), args.out)
