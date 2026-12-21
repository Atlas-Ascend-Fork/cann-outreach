#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AddCustom 算子测试数据生成脚本
生成 shape 为 [N2, N1] 的 float16 输入 x、y 及期望输出 golden z = x + y。

用法:
    python3 gen_data.py [N2] [N1] [输出目录]
默认: N2=16, N1=256, 输出到 ./input 目录

注意: 为满足Kernel侧分块搬运的32B对齐要求,
     N2 * N1 需为 128 的整数倍(默认 BLOCK_DIM=1, TILE_NUM=8)。
"""
import os
import sys

import numpy as np


def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "input")

    total = n2 * n1
    assert total % 128 == 0, "N2 * N1 必须为128的整数倍, 当前=%d" % total

    os.makedirs(out_dir, exist_ok=True)

    x = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    y = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    # 期望结果(参考CPU侧计算), 最终仍以float16存储与NPU输出对齐
    z = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.tofile(os.path.join(out_dir, "input_x.bin"))
    y.tofile(os.path.join(out_dir, "input_y.bin"))
    z.tofile(os.path.join(out_dir, "golden_z.bin"))

    print("[INFO] shape = [%d, %d], dtype = float16" % (n2, n1))
    print("[INFO] 生成文件:")
    print("  %s/input_x.bin" % out_dir)
    print("  %s/input_y.bin" % out_dir)
    print("  %s/golden_z.bin" % out_dir)


if __name__ == "__main__":
    main()
