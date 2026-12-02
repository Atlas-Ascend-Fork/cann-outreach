#!/usr/bin/env python3
# coding=utf-8
"""生成 add_custom 算子的输入数据与真值数据（golden）。

规格：z = x + y，x/y/z 均为 float16、ND 格式、二维 Shape [N2, N1]。

输出文件（相对工程根目录）：
  ./input/input_x.bin   : 输入 x，float16，N2 * N1 个元素
  ./input/input_y.bin   : 输入 y，float16，N2 * N1 个元素
  ./output/golden.bin   : 真值 z = x + y，float16，N2 * N1 个元素

用法：python3 scripts/gen_data.py [N2] [N1] [seed]
     默认 Shape = [8, 2048]，默认随机种子 2026。
"""
import os
import sys

import numpy as np

DEFAULT_N2 = 8
DEFAULT_N1 = 2048
DEFAULT_SEED = 2026

INPUT_DIR = "./input"
OUTPUT_DIR = "./output"
INPUT_X_PATH = os.path.join(INPUT_DIR, "input_x.bin")
INPUT_Y_PATH = os.path.join(INPUT_DIR, "input_y.bin")
GOLDEN_PATH = os.path.join(OUTPUT_DIR, "golden.bin")


def gen_golden_data(n2, n1, seed=DEFAULT_SEED):
    """生成两个 float16 输入张量及 float16 真值结果。"""
    rng = np.random.default_rng(seed)
    # 取值范围适中，避免 half 溢出；加法结果仍可精确表示为 float16 量级。
    input_x = rng.uniform(-8.0, 8.0, size=(n2, n1)).astype(np.float16)
    input_y = rng.uniform(-8.0, 8.0, size=(n2, n1)).astype(np.float16)
    golden = (input_x + input_y).astype(np.float16)

    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    input_x.tofile(INPUT_X_PATH)
    input_y.tofile(INPUT_Y_PATH)
    golden.tofile(GOLDEN_PATH)

    print("[INFO] shape=[{}, {}], dtype=float16, format=ND, seed={}".format(n2, n1, seed))
    print("[INFO] generated {} ({} bytes)".format(INPUT_X_PATH, input_x.nbytes))
    print("[INFO] generated {} ({} bytes)".format(INPUT_Y_PATH, input_y.nbytes))
    print("[INFO] generated {} ({} bytes)".format(GOLDEN_PATH, golden.nbytes))


def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N2
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_N1
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_SEED
    if n2 <= 0 or n1 <= 0:
        raise ValueError("N2 and N1 must be positive integers, got [{}, {}]".format(n2, n1))
    gen_golden_data(n2, n1, seed)


if __name__ == "__main__":
    main()
