#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子结果验证脚本
对比算子输出与期望输出，计算误差统计
"""

import numpy as np
import os
import argparse
import sys

def verify_atanh_result(output_dir="test_data", atol=1e-3, rtol=1e-3):
    """
    验证 atanh 算子输出结果
    
    Args:
        output_dir: 包含输入、期望输出和实际输出的目录
        atol: 绝对误差容限
        rtol: 相对误差容限
    
    Returns:
        True if verification passes, False otherwise
    """
    # 读取 shape
    shape_path = os.path.join(output_dir, "shape.txt")
    if not os.path.exists(shape_path):
        print(f"Error: shape.txt not found in {output_dir}")
        return False
    
    with open(shape_path, "r") as f:
        shape = tuple(map(int, f.read().split()))
    
    # 读取输入数据
    input_path = os.path.join(output_dir, "input.bin")
    if not os.path.exists(input_path):
        print(f"Error: input.bin not found in {output_dir}")
        return False
    
    x = np.fromfile(input_path, dtype=np.float16).reshape(shape)
    
    # 读取期望输出
    expected_path = os.path.join(output_dir, "output_expected.bin")
    if not os.path.exists(expected_path):
        print(f"Error: output_expected.bin not found in {output_dir}")
        return False
    
    y_expected = np.fromfile(expected_path, dtype=np.float16).reshape(shape)
    
    # 读取实际输出（假设算子运行后生成 output.bin）
    actual_path = os.path.join(output_dir, "output.bin")
    if not os.path.exists(actual_path):
        print(f"Error: output.bin not found in {output_dir}")
        print("Please run the operator first to generate actual output")
        return False
    
    y_actual = np.fromfile(actual_path, dtype=np.float16).reshape(shape)
    
    # 计算误差
    abs_error = np.abs(y_actual.astype(np.float32) - y_expected.astype(np.float32))
    rel_error = abs_error / (np.abs(y_expected.astype(np.float32) + 1e-8))
    
    # 统计信息
    max_abs_error = np.max(abs_error)
    mean_abs_error = np.mean(abs_error)
    max_rel_error = np.max(rel_error)
    mean_rel_error = np.mean(rel_error)
    
    # 判断是否通过验证
    passed = (max_abs_error <= atol) or (max_rel_error <= rtol)
    
    print("=" * 60)
    print("atanh Operator Verification Report")
    print("=" * 60)
    print(f"Shape: {shape}")
    print(f"Total elements: {x.size}")
    print(f"")
    print(f"Absolute Error Statistics:")
    print(f"  Max absolute error:  {max_abs_error:.6e}")
    print(f"  Mean absolute error: {mean_abs_error:.6e}")
    print(f"")
    print(f"Relative Error Statistics:")
    print(f"  Max relative error:  {max_rel_error:.6e}")
    print(f"  Mean relative error: {mean_rel_error:.6e}")
    print(f"")
    print(f"Tolerance: atol={atol}, rtol={rtol}")
    print(f"Verification result: {'PASS' if passed else 'FAIL'}")
    print("=" * 60)
    
    return passed

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify atanh operator output")
    parser.add_argument("--output-dir", type=str, default="test_data",
                        help="Directory containing test data and results")
    parser.add_argument("--atol", type=float, default=1e-3,
                        help="Absolute tolerance")
    parser.add_argument("--rtol", type=float, default=1e-3,
                        help="Relative tolerance")
    
    args = parser.parse_args()
    
    passed = verify_atanh_result(args.output_dir, args.atol, args.rtol)
    sys.exit(0 if passed else 1)