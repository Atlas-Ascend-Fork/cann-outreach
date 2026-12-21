#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 测试数据生成脚本
生成随机 float16 输入数据并保存为二进制文件, 供算子验证使用。
"""

import argparse
import os
import struct
import sys

import numpy as np


def generate_test_data(data_dir, n_rows=4, n_cols=4, dtype=np.float16):
    """生成随机测试数据。"""
    os.makedirs(data_dir, exist_ok=True)

    # 生成随机数据
    x_data = np.random.rand(n_rows, n_cols).astype(dtype)
    y_data = np.random.rand(n_rows, n_cols).astype(dtype)

    # 计算预期结果
    z_expected = (x_data.astype(np.float32) + y_data.astype(np.float32)).astype(dtype)

    # 保存输入数据
    x_path = os.path.join(data_dir, "x.bin")
    y_path = os.path.join(data_dir, "y.bin")
    z_path = os.path.join(data_dir, "z_expected.bin")

    x_data.astype(dtype).tofile(x_path)
    y_data.astype(dtype).tofile(y_path)
    z_expected.astype(dtype).tofile(z_path)

    print(f"[INFO] 生成测试数据:")
    print(f"  Shape: [{n_rows}, {n_cols}]")
    print(f"  数据类型: float16")
    print(f"  输入 x:  {x_path}")
    print(f"  输入 y:  {y_path}")
    print(f"  预期 z:  {z_path}")

    return x_path, y_path, z_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成 add_custom 测试数据")
    parser.add_argument("--data_dir", type=str, default="scripts/test_data",
                        help="测试数据输出目录")
    parser.add_argument("--rows", type=int, default=4, help="矩阵行数 N2")
    parser.add_argument("--cols", type=int, default=4, help="矩阵列数 N1")

    args = parser.parse_args()
    generate_test_data(args.data_dir, args.rows, args.cols)