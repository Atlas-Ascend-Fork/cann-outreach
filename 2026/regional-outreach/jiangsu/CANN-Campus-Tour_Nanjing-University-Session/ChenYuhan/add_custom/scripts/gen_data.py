#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 add_custom 算子的输入数据（float16, ND格式, 2维[N1, N2]）。
输出文件（float16以原始二进制保存）：
    input_0.bin  -- x
    input_1.bin  -- y
    golden.bin   -- 期望输出 z = x + y（float32保存，便于高精度对比）
"""
import numpy as np
import os

SHAPE = [8, 2048]          # 2维形状 [N1, N2]
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    total = SHAPE[0] * SHAPE[1]

    x = np.random.uniform(-10.0, 10.0, total).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, total).astype(np.float16)
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float32)

    x.tofile(os.path.join(DATA_DIR, "input_0.bin"))
    y.tofile(os.path.join(DATA_DIR, "input_1.bin"))
    golden.tofile(os.path.join(DATA_DIR, "golden.bin"))
    print(f"gen_data done: shape={SHAPE}, files written to {os.path.abspath(DATA_DIR)}")


if __name__ == "__main__":
    main()
