#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_data.py — 生成 add_custom 算子的测试数据

生成三个二进制文件（float16，小端）：
    x.bin        输入张量 x
    y.bin        输入张量 y
    golden.bin   期望输出 z = x + y

用法：
    python3 gen_data.py                 # 默认 shape [16, 512]
    python3 gen_data.py 32 1024        # 指定二维 shape [N2, N1]
"""
import sys
import numpy as np


def gen_data(n2: int, n1: int):
    total_length = n2 * n1
    block_divisor = 1 * 2 * 8  # BLOCK_DIM * BUFFER_NUM * TILE_NUM
    if total_length % block_divisor != 0:
        raise SystemExit(
            f"[ERROR] totalLength({total_length}) must be divisible by "
            f"{block_divisor} (= BLOCK_DIM * BUFFER_NUM * TILE_NUM)"
        )
    x = (np.random.rand(total_length) - 0.5).astype(np.float16)
    y = (np.random.rand(total_length) - 0.5).astype(np.float16)
    golden = (x + y).astype(np.float16)
    x.tofile("x.bin")
    y.tofile("y.bin")
    golden.tofile("golden.bin")
    print(f"[INFO] shape = [{n2}, {n1}], totalLength = {total_length}")
    print("[INFO] generated x.bin, y.bin, golden.bin")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        n2, n1 = int(sys.argv[1]), int(sys.argv[2])
    else:
        n2, n1 = 16, 512
    gen_data(n2, n1)
