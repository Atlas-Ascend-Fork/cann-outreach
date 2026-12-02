#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 算子测试数据生成脚本
在当前目录生成 input_x.bin（float16 随机输入）与 golden_y.bin（期望输出 y = max(x, 0)）
用法：python3 gen_data.py [元素个数] [输出目录]
"""
import os
import sys
import numpy as np

TOTAL_LENGTH = 4096  # 默认元素个数，可按 [N4, N3, N2, N1] 自行修改


def main():
    total_length = int(sys.argv[1]) if len(sys.argv) > 1 else TOTAL_LENGTH
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))

    # 生成 [-10, 10) 范围内的 float16 随机数，包含负值以覆盖 ReLU 截断逻辑
    x = (np.random.rand(total_length) * 20.0 - 10.0).astype(np.float16)
    golden = np.maximum(x, np.float16(0)).astype(np.float16)

    x_path = os.path.join(out_dir, "input_x.bin")
    golden_path = os.path.join(out_dir, "golden_y.bin")
    x.tofile(x_path)
    golden.tofile(golden_path)

    print("input shape : [4, 16, 8, 8] (total {})".format(total_length))
    print("dtype       : float16")
    print("input file  : {}".format(x_path))
    print("golden file : {}".format(golden_path))


if __name__ == "__main__":
    main()
