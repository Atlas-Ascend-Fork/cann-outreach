#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Relu 算子验证用的输入数据 (float16, ND 格式)。

用法:
    python3 gen_data.py [shape] [输出目录]
示例:
    python3 gen_data.py 4,8,16,32 ./data
"""
import sys
import os
import numpy as np


def main():
    shape = [4, 8, 16, 32]  # 默认 4 维 Shape [N4, N3, N2, N1]
    out_dir = "./data"

    if len(sys.argv) > 1 and sys.argv[1]:
        shape = [int(x) for x in sys.argv[1].split(",") if x]
        if len(shape) != 4:
            print("错误: shape 必须为 4 维, 如 4,8,16,32")
            return 1
    if len(sys.argv) > 2:
        out_dir = sys.argv[2]

    os.makedirs(out_dir, exist_ok=True)

    # 随机 float16 数据，含正负值，确保覆盖 ReLU 两个分支
    np.random.seed(0)
    x = (np.random.uniform(-5.0, 5.0, shape)).astype(np.float16)

    x_path = os.path.join(out_dir, "input.bin")
    x.tofile(x_path)

    print("Shape: %s" % (shape,))
    print("输入已生成: %s (%d bytes)" % (x_path, x.nbytes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
