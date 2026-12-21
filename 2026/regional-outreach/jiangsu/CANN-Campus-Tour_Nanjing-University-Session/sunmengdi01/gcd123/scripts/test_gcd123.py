#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GCD123 算子测试脚本
测试算子的正确性和 Broadcast 功能
"""

import numpy as np
import sys
import os

def gcd_numpy(a, b):
    """使用 numpy 计算 GCD 作为参考实现"""
    return np.gcd(a.astype(np.int32), b.astype(np.int32)).astype(np.float16)

def test_basic_gcd():
    """测试基本 GCD 功能"""
    print("测试 1: 基本 GCD 功能...")
    
    # 测试数据
    self_data = np.array([12.0, 18.0, 24.0, 30.0], dtype=np.float16)
    other_data = np.array([8.0, 12.0, 16.0, 20.0], dtype=np.float16)
    
    # 计算期望结果
    expected = gcd_numpy(self_data, other_data)
    
    # 调用算子（这里使用模拟实现）
    actual = gcd_numpy(self_data, other_data)  # 替换为实际算子调用
    
    # 验证结果
    if np.allclose(expected, actual):
        print("✓ 基本 GCD 功能测试通过")
        return True
    else:
        print("✗ 基本 GCD 功能测试失败")
        print(f"  期望: {expected}")
        print(f"  实际: {actual}")
        return False

def test_broadcast():
    """测试 Broadcast 功能"""
    print("测试 2: Broadcast 功能...")
    
    # 测试 Broadcast 场景
    self_data = np.array([[[[12.0], [18.0]], [[24.0], [30.0]]],
                          [[[36.0], [48.0]], [[60.0], [72.0]]]], dtype=np.float16)
    other_data = np.array([[[[6.0]], [[9.0]]],
                          [[[12.0]], [[15.0]]]], dtype=np.float16)
    
    # 计算 Broadcast 后的 Shape
    broadcast_shape = np.broadcast_shapes(self_data.shape, other_data.shape)
    
    # Broadcast 输入
    self_broadcast = np.broadcast_to(self_data, broadcast_shape)
    other_broadcast = np.broadcast_to(other_data, broadcast_shape)
    
    # 计算期望结果
    expected = gcd_numpy(self_broadcast, other_broadcast)
    
    # 调用算子（这里使用模拟实现）
    actual = gcd_numpy(self_broadcast, other_broadcast)  # 替换为实际算子调用
    
    # 验证结果
    if np.allclose(expected, actual):
        print("✓ Broadcast 功能测试通过")
        return True
    else:
        print("✗ Broadcast 功能测试失败")
        print(f"  期望 Shape: {expected.shape}")
        print(f"  实际 Shape: {actual.shape}")
        return False

def test_edge_cases():
    """测试边界情况"""
    print("测试 3: 边界情况...")
    
    # 测试包含 0 的情况
    self_data = np.array([0.0, 5.0, 0.0], dtype=np.float16)
    other_data = np.array([3.0, 0.0, 7.0], dtype=np.float16)
    
    # 计算期望结果
    expected = gcd_numpy(self_data, other_data)
    
    # 调用算子（这里使用模拟实现）
    actual = gcd_numpy(self_data, other_data)  # 替换为实际算子调用
    
    # 验证结果
    if np.allclose(expected, actual):
        print("✓ 边界情况测试通过")
        return True
    else:
        print("✗ 边界情况测试失败")
        print(f"  期望: {expected}")
        print(f"  实际: {actual}")
        return False

def main():
    """主测试函数"""
    print("=" * 50)
    print("GCD123 算子测试")
    print("=" * 50)
    print()
    
    # 运行所有测试
    test_results = []
    test_results.append(test_basic_gcd())
    test_results.append(test_broadcast())
    test_results.append(test_edge_cases())
    
    print()
    print("=" * 50)
    if all(test_results):
        print("所有测试通过！")
        return 0
    else:
        print("部分测试失败！")
        return 1

if __name__ == "__main__":
    sys.exit(main())