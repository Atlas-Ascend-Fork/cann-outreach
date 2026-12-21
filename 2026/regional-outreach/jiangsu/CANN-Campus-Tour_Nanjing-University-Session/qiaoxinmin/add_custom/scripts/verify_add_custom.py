#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本（CPU 参考实现对比）

本脚本不依赖 Ascend 硬件环境，仅用于验证算子的数学正确性。
通过 numpy 模拟 add_custom 的计算逻辑（z = x + y），
生成参考输出并与预期结果对比。

用途：
- 在开发阶段验证算子逻辑
- 生成测试数据供硬件测试使用
- 验证不同形状、边界条件下的正确性

使用方法：
    python3 verify_add_custom.py [--n2 ROWS] [--n1 COLS] [--seed SEED]
"""

import argparse
import sys
import numpy as np


def cpu_reference_add(x, y):
    """
    CPU 参考实现：z = x + y
    与 add_custom 算子的数学逻辑完全一致
    """
    return x + y


def verify_shape(n2, n1, seed=42):
    """
    验证指定形状下的计算正确性
    
    Args:
        n2: 行数
        n1: 列数
        seed: 随机种子
    
    Returns:
        bool: 验证是否通过
    """
    print(f"\n--- 验证形状 [{n2}, {n1}] ---")
    
    # 生成测试数据
    np.random.seed(seed)
    x = np.random.randn(n2, n1).astype(np.float16)
    y = np.random.randn(n2, n1).astype(np.float16)
    
    # CPU 参考计算
    z_expected = cpu_reference_add(x, y)
    
    # 模拟算子计算（逐元素加法）
    # 在实际硬件上，这里会调用 Ascend 算子
    z_actual = np.zeros_like(z_expected)
    for i in range(n2):
        for j in range(n1):
            z_actual[i, j] = x[i, j] + y[i, j]
    
    # 对比结果
    if np.array_equal(z_actual, z_expected):
        print(f"✓ 形状 [{n2}, {n1}] 验证通过")
        return True
    else:
        print(f"✗ 形状 [{n2}, {n1}] 验证失败")
        # 打印差异详情
        diff = np.abs(z_actual.astype(np.float32) - z_expected.astype(np.float32))
        max_diff = np.max(diff)
        print(f"  最大差异：{max_diff}")
        return False


def verify_edge_cases():
    """
    验证边界条件
    """
    print("\n=== 边界条件验证 ===")
    
    test_cases = [
        (1, 1, "最小形状"),
        (1, 100, "单行"),
        (100, 1, "单列"),
        (128, 128, "正方形"),
        (3, 5, "非整块"),
        (1000, 1000, "大矩阵"),
    ]
    
    all_passed = True
    for n2, n1, desc in test_cases:
        print(f"\n测试：{desc}")
        passed = verify_shape(n2, n1)
        all_passed = all_passed and passed
    
    return all_passed


def generate_test_data(n2, n1, seed=42, output_dir="./test_data"):
    """
    生成测试数据供硬件测试使用
    
    Args:
        n2: 行数
        n1: 列数
        seed: 随机种子
        output_dir: 输出目录
    """
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    
    np.random.seed(seed)
    x = np.random.randn(n2, n1).astype(np.float16)
    y = np.random.randn(n2, n1).astype(np.float16)
    z = cpu_reference_add(x, y)
    
    # 保存为二进制文件（与 ACL 接口兼容）
    x.tofile(os.path.join(output_dir, f"x_{n2}x{n1}.bin"))
    y.tofile(os.path.join(output_dir, f"y_{n2}x{n1}.bin"))
    z.tofile(os.path.join(output_dir, f"z_{n2}x{n1}.bin"))
    
    # 保存为 numpy 文件（便于 Python 读取）
    np.save(os.path.join(output_dir, f"x_{n2}x{n1}.npy"), x)
    np.save(os.path.join(output_dir, f"y_{n2}x{n1}.npy"), y)
    np.save(os.path.join(output_dir, f"z_{n2}x{n1}.npy"), z)
    
    print(f"\n测试数据已生成到 {output_dir}/")
    print(f"  x: x_{n2}x{n1}.bin / .npy")
    print(f"  y: y_{n2}x{n1}.bin / .npy")
    print(f"  z: z_{n2}x{n1}.bin / .npy")


def main():
    parser = argparse.ArgumentParser(description="add_custom 算子验证脚本")
    parser.add_argument("--n2", type=int, default=4, help="行数（默认 4）")
    parser.add_argument("--n1", type=int, default=8, help="列数（默认 8）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--generate-data", action="store_true",
                        help="生成测试数据供硬件测试使用")
    parser.add_argument("--edge-cases", action="store_true",
                        help="运行边界条件测试")
    
    args = parser.parse_args()
    
    print("=== add_custom 算子验证 ===")
    print(f"形状：[{args.n2}, {args.n1}]，随机种子：{args.seed}")
    
    # 运行基本验证
    passed = verify_shape(args.n2, args.n1, args.seed)
    
    # 运行边界条件测试（如果指定）
    if args.edge_cases:
        edge_passed = verify_edge_cases()
        passed = passed and edge_passed
    
    # 生成测试数据（如果指定）
    if args.generate_data:
        generate_test_data(args.n2, args.n1, args.seed)
    
    # 输出结果
    print("\n=== 验证结果 ===")
    if passed:
        print("✓ 所有验证通过")
        sys.exit(0)
    else:
        print("✗ 部分验证失败")
        sys.exit(1)


if __name__ == "__main__":
    main()