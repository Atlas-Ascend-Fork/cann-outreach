#!/usr/bin/env python3
"""AddCustom 算子测试数据与真值（golden）生成脚本。

用法（在算子工程根目录 add_custom/ 下执行）:
    python3 scripts/gen_data.py

生成:
    input/{case1..case4}_x.bin       fp16 原始数据
    input/{case1..case4}_y.bin       fp16 原始数据
    input/{case1..case4}_golden.bin  期望输出（numpy broadcast 相加的真值）

数据为 1..16 的小整数，fp16 精确表示、加法结果精确，可逐元素严格比对。
依赖: numpy
"""
import os

import numpy as np

# (用例 id, x shape, y shape)
CASES = [
    ("case1", (8, 2048), (8, 2048)),
    ("case2", (1, 2048), (8, 2048)),
    ("case3", (8, 1), (8, 2048)),
    ("case4", (8, 1), (1, 2048)),
]


def base_value(r, c):
    return (r * 7 + c * 3 + 1) % 16 + 1


def gen(shape):
    """按 AddCustomTest/main.cpp 相同的取值公式生成数据（shape 为 1 的维广播时索引恒 0）。"""
    arr = np.zeros(shape, dtype=np.float16)
    for r in range(shape[0]):
        sr = 0 if shape[0] == 1 else r
        for c in range(shape[1]):
            sc = 0 if shape[1] == 1 else c
            arr[r, c] = base_value(sr, sc)
    return arr


def main():
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    for name, xs, ys in CASES:
        x = gen(xs)
        y = gen(ys)
        z = x + y  # numpy 自动 broadcast，与算子语义一致
        x.tofile(os.path.join("input", f"{name}_x.bin"))
        y.tofile(os.path.join("input", f"{name}_y.bin"))
        z.tofile(os.path.join("input", f"{name}_golden.bin"))
        print(f"generated {name}: x{xs} + y{ys} -> {z.shape}")
    print("done: input/*.bin")


if __name__ == "__main__":
    main()
