#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的测试数据。

在脚本目录下生成 input_x.npy / input_y.npy / golden_z.npy，
其中 golden_z = x + y，供 verify_result.py 比对。
"""
import os
import numpy as np

SHAPE = [128, 256]  # 二维 shape [N2, N1]，可按需修改
DTYPE = np.float16


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    x = np.random.rand(*SHAPE).astype(DTYPE)
    y = np.random.rand(*SHAPE).astype(DTYPE)
    z = (x + y).astype(DTYPE)

    np.save(os.path.join(out_dir, "input_x.npy"), x)
    np.save(os.path.join(out_dir, "input_y.npy"), y)
    np.save(os.path.join(out_dir, "golden_z.npy"), z)
    print(f"[INFO] shape={SHAPE} dtype={DTYPE}")
    print("[INFO] generated: input_x.npy, input_y.npy, golden_z.npy")


if __name__ == "__main__":
    main()
