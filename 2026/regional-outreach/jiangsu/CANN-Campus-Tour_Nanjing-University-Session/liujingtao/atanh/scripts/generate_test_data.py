#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子测试数据生成脚本
生成随机 fp16 测试数据，用于验证算子正确性
"""

import numpy as np
import os
import argparse

def generate_atanh_test_data(shape, output_dir="test_data", dtype=np.float16):
    """
    生成 atanh 测试数据
    
    Args:
        shape: 输入张量形状，如 [2, 3, 4, 5]
        output_dir: 输出目录
        dtype: 数据类型，默认 float16
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成随机数据，范围 [-0.99, 0.99] 避免溢出
    # atanh(x) 在 |x| >= 1 时无定义（返回 inf 或 nan）
    x = np.random.uniform(-0.99, 0.99, size=shape).astype(dtype)
    
    # 计算期望输出（使用 NumPy 的 arctanh）
    y_expected = np.arctanh(x.astype(np.float32)).astype(dtype)
    
    # 保存输入和期望输出
    input_path = os.path.join(output_dir, "input.bin")
    output_path = os.path.join(output_dir, "output_expected.bin")
    
    x.tofile(input_path)
    y_expected.tofile(output_path)
    
    # 保存 shape 信息
    shape_path = os.path.join(output_dir, "shape.txt")
    with open(shape_path, "w") as f:
        f.write(" ".join(map(str, shape)))
    
    print(f"Generated test data in {output_dir}/")
    print(f"  Input shape: {shape}")
    print(f"  Data type: {dtype}")
    print(f"  Input range: [{x.min():.6f}, {x.max():.6f}]")
    print(f"  Output range: [{y_expected.min():.6f}, {y_expected.max():.6f}]")
    print(f"  Files: input.bin, output_expected.bin, shape.txt")
    
    return input_path, output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate atanh test data")
    parser.add_argument("--shape", type=str, default="2 3 4 5",
                        help="Input shape, space-separated, e.g. '2 3 4 5'")
    parser.add_argument("--output-dir", type=str, default="test_data",
                        help="Output directory for test data")
    
    args = parser.parse_args()
    
    # 解析 shape
    shape = tuple(map(int, args.shape.split()))
    
    # 生成数据
    generate_atanh_test_data(shape, args.output_dir)