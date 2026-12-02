#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Relu 算子测试数据生成脚本。

生成两个二进制文件（均为 float16 原始数据，按行优先顺序展平）：
  <input-dir>/input_x.bin : 输入数据 x
  <output-dir>/golden.bin : golden 结果 y = max(x, 0)

用法：
  python3 scripts/gen_data.py --shape 2,2,4,128 --input-dir ./input --output-dir ./output
"""

import argparse
import os

import numpy as np

SHAPE_DIM_NUM = 4
SEPARATORS = (",", " ", "\t", "x", "X", "*", "[", "]")
ELEMENT_SIZE = 2  # float16 字节数


def parse_shape(text):
    """把 '2,2,4,128' / '2 2 4 128' / '[2,2,4,128]' 解析成 4 维整数列表。"""
    normalized = text
    for sep in SEPARATORS:
        normalized = normalized.replace(sep, ",")
    parts = [item for item in normalized.split(",") if item.strip() != ""]
    if len(parts) != SHAPE_DIM_NUM:
        raise ValueError(
            "shape 必须是 4 维，例如 2,2,4,128，当前输入为: {}".format(text)
        )
    try:
        dims = [int(item) for item in parts]
    except ValueError:
        raise ValueError("shape 各维必须为整数，当前输入为: {}".format(text))
    if any(dim <= 0 for dim in dims):
        raise ValueError("shape 各维必须大于 0，当前输入为: {}".format(text))
    return dims


def main():
    parser = argparse.ArgumentParser(description="生成 Relu 算子测试输入与 golden 数据")
    parser.add_argument("--shape", default="2,2,4,128",
                        help="4 维 shape，使用逗号或空格分隔，默认 2,2,4,128")
    parser.add_argument("--input-dir", default="./input", help="输入数据输出目录，默认 ./input")
    parser.add_argument("--output-dir", default="./output", help="golden 数据输出目录，默认 ./output")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，默认 0")
    parser.add_argument("--low", type=float, default=-10.0, help="均匀分布下界，默认 -10.0")
    parser.add_argument("--high", type=float, default=10.0, help="均匀分布上界，默认 10.0")
    args = parser.parse_args()

    if args.low >= args.high:
        parser.error("--low 必须小于 --high")

    try:
        shape = parse_shape(args.shape)
    except ValueError as err:
        parser.error(str(err))
    rng = np.random.default_rng(args.seed)
    x = rng.uniform(args.low, args.high, size=shape).astype(np.float16)
    golden = np.maximum(x, np.float16(0.0)).astype(np.float16)

    os.makedirs(args.input_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    input_path = os.path.join(args.input_dir, "input_x.bin")
    golden_path = os.path.join(args.output_dir, "golden.bin")
    x.tofile(input_path)
    golden.tofile(golden_path)

    print("[gen_data] shape      = {}".format(shape))
    print("[gen_data] dtype      = float16, elements = {}, bytes = {}".format(
        x.size, x.size * ELEMENT_SIZE))
    print("[gen_data] input      = {}".format(os.path.abspath(input_path)))
    print("[gen_data] golden     = {}".format(os.path.abspath(golden_path)))
    print("[gen_data] 负值元素个数 = {}".format(int(np.count_nonzero(x < 0))))


if __name__ == "__main__":
    main()
