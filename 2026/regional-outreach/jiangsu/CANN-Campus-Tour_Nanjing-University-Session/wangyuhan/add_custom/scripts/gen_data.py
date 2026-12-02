#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子测试数据生成脚本

作用：
  生成两个二维 float16 张量 x、y，分别保存为 bin 文件，供算子执行时作为输入；
  同时保存一份 numpy 参考结果 x + y，供 verify.py 比对。

注意：
  Ascend 侧 bin 文件为“原始二进制按行展平”，这里用 numpy 直接 tofile，
  不需要额外 padding（二维 ND、float16）。

用法：
  python3 gen_data.py --shape 64 128 --out ./data
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="生成 add_custom 测试数据")
    parser.add_argument("--shape", nargs=2, type=int, default=[64, 128],
                        metavar=("N2", "N1"),
                        help="输入张量的二维形状，默认 64 128")
    parser.add_argument("--out", type=str, default="./data",
                        help="数据输出目录，默认 ./data")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    args = parser.parse_args()

    n2, n1 = args.shape
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # float16 随机数，范围控制在 [-8, 8]，避免溢出
    x = rng.uniform(-8, 8, size=(n2, n1)).astype(np.float16)
    y = rng.uniform(-8, 8, size=(n2, n1)).astype(np.float16)
    # 参考结果：numpy 端也算 float16，保证与硬件结果逐位可比
    z_ref = (x + y).astype(np.float16)

    x_path = os.path.join(args.out, "input_x.bin")
    y_path = os.path.join(args.out, "input_y.bin")
    z_path = os.path.join(args.out, "golden_z.bin")

    x.tofile(x_path)
    y.tofile(y_path)
    z_ref.tofile(z_path)

    print(f"[INFO] shape        : ({n2}, {n1})")
    print(f"[INFO] 元素总数      : {n2 * n1}")
    print(f"[INFO] input_x.bin  : {x_path}")
    print(f"[INFO] input_y.bin  : {y_path}")
    print(f"[INFO] golden_z.bin : {z_path}")


if __name__ == "__main__":
    main()
