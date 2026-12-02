#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AddCustom 算子测试数据生成脚本

随机生成 float16 输入数据 x.bin、y.bin，并用 numpy 计算黄金输出 z_golden.bin，
供 CPU 调试模式与 NPU 模式验证使用。

用法:
    python3 scripts/gen_data.py --shape 2048,1024 --output_path scripts/data

约束:
    输入元素总数（N2 * N1）需为 16 的倍数（float16 按 32 字节对齐）。
"""
import argparse
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="生成 AddCustom 算子测试数据")
    parser.add_argument("--shape", type=str, default="2048,1024",
                        help="输入张量 shape（2 维 [N2,N1]，逗号分隔），默认 2048,1024")
    parser.add_argument("--output_path", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
                        help="数据输出目录，默认 scripts/data")
    parser.add_argument("--seed", type=int, default=1234, help="随机种子，默认 1234")
    return parser.parse_args()


def main():
    args = parse_args()
    shape = tuple(int(v) for v in args.shape.split(",") if v.strip())
    if len(shape) != 2:
        raise ValueError("shape 必须为 2 维，例如 2048,1024，当前为: %s" % args.shape)
    total = int(np.prod(shape))
    if total % 16 != 0:
        raise ValueError(
            "元素总数 %d 必须为 16 的倍数（32 字节对齐），请调整 shape" % total)

    np.random.seed(args.seed)
    x = np.random.uniform(-1.0, 1.0, size=shape).astype(np.float16)
    y = np.random.uniform(-1.0, 1.0, size=shape).astype(np.float16)
    z_golden = (x + y).astype(np.float16)

    os.makedirs(args.output_path, exist_ok=True)
    x_path = os.path.join(args.output_path, "x.bin")
    y_path = os.path.join(args.output_path, "y.bin")
    z_path = os.path.join(args.output_path, "z_golden.bin")
    x.tofile(x_path)
    y.tofile(y_path)
    z_golden.tofile(z_path)

    print("shape       : %s" % (shape,))
    print("dtype       : float16")
    print("x.bin       : %s" % x_path)
    print("y.bin       : %s" % y_path)
    print("z_golden.bin: %s" % z_path)


if __name__ == "__main__":
    main()
