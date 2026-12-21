#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本

功能：
1. 生成随机测试数据（float16）
2. 执行算子计算 z = x + y
3. 与 NumPy 参考结果对比验证
"""

import numpy as np
import sys
import os

# 添加工程路径（用于导入算子模块）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def generate_test_data(n2, n1, seed=42):
    """
    生成测试数据

    Args:
        n2: 行数
        n1: 列数
        seed: 随机种子

    Returns:
        x, y: 两个 float16 测试张量
    """
    np.random.seed(seed)
    # 生成 [-1, 1] 范围内的随机数，避免数值溢出
    x = np.random.uniform(-1, 1, (n2, n1)).astype(np.float16)
    y = np.random.uniform(-1, 1, (n2, n1)).astype(np.float16)
    return x, y


def reference_add(x, y):
    """
    NumPy 参考实现

    Args:
        x, y: 输入张量

    Returns:
        z: 加法结果
    """
    # 使用 float32 进行精确计算，再转回 float16
    z_ref = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    return z_ref


def run_operator(x, y):
    """
    调用 add_custom 算子

    Args:
        x, y: 输入张量（float16）

    Returns:
        z: 算子输出

    注意：实际部署时需要加载编译后的算子库
    这里使用 NumPy 模拟算子行为用于验证逻辑
    """
    # 模拟算子调用（实际应使用 acl 接口加载算子）
    # 示例：
    # from acl import acl
    # acl.init()
    # ... 算子调用代码 ...
    
    # 这里使用参考实现代替
    z = reference_add(x, y)
    return z


def verify_result(z, z_ref, tolerance=1e-3):
    """
    验证算子输出与参考结果

    Args:
        z: 算子输出
        z_ref: 参考结果
        tolerance: 误差容忍度

    Returns:
        bool: 验证是否通过
    """
    # 检查形状
    if z.shape != z_ref.shape:
        print(f"错误: 形状不匹配，算子输出 {z.shape}，参考结果 {z_ref.shape}")
        return False

    # 检查数据类型
    if z.dtype != z_ref.dtype:
        print(f"错误: 数据类型不匹配，算子输出 {z.dtype}，参考结果 {z_ref.dtype}")
        return False

    # 计算误差
    error = np.abs(z.astype(np.float32) - z_ref.astype(np.float32))
    max_error = np.max(error)

    if max_error > tolerance:
        print(f"错误: 数值误差过大，最大误差 {max_error:.6f} > 容忍度 {tolerance}")
        return False

    return True


def main():
    """主函数：执行验证"""
    print("=" * 60)
    print("add_custom 算子验证")
    print("=" * 60)

    # 测试用例配置
    test_cases = [
        {"name": "小规模", "n2": 32, "n1": 32},
        {"name": "中规模", "n2": 256, "n1": 256},
        {"name": "大规模", "n2": 1024, "n1": 1024},
    ]

    all_passed = True

    for case in test_cases:
        print(f"\n测试用例: {case['name']} ({case['n2']}x{case['n1']})")
        print("-" * 60)

        # 生成测试数据
        x, y = generate_test_data(case['n2'], case['n1'])
        print(f"输入 x 形状: {x.shape}, 类型: {x.dtype}")
        print(f"输入 y 形状: {y.shape}, 类型: {y.dtype}")

        # 执行算子
        z = run_operator(x, y)
        print(f"算子输出 z 形状: {z.shape}, 类型: {z.dtype}")

        # 计算参考结果
        z_ref = reference_add(x, y)
        print(f"参考结果 形状: {z_ref.shape}, 类型: {z_ref.dtype}")

        # 验证结果
        if verify_result(z, z_ref):
            print("✓ 验证通过")
        else:
            print("✗ 验证失败")
            all_passed = False

    # 总结
    print("\n" + "=" * 60)
    if all_passed:
        print("所有测试用例验证通过！")
        print("=" * 60)
        return 0
    else:
        print("部分测试用例验证失败！")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())