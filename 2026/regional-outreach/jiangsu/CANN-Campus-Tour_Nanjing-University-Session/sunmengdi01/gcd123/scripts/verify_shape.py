#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shape 和 Broadcast 验证脚本
验证输入输出的 Shape 关系是否正确
"""

import numpy as np
import sys

def verify_broadcast_shape(self_shape, other_shape):
    """
    验证两个 Shape 是否满足 Broadcast 关系
    返回: (是否满足, Broadcast 后的 Shape)
    """
    # 确保 Shape 维度一致（都是4维）
    if len(self_shape) != 4 or len(other_shape) != 4:
        return False, None
    
    # 计算 Broadcast 后的 Shape
    result_shape = []
    for i in range(4):
        if self_shape[i] == other_shape[i]:
            result_shape.append(self_shape[i])
        elif self_shape[i] == 1:
            result_shape.append(other_shape[i])
        elif other_shape[i] == 1:
            result_shape.append(self_shape[i])
        else:
            # 不满足 Broadcast 关系
            return False, None
    
    return True, tuple(result_shape)

def test_shape_validation():
    """测试 Shape 验证功能"""
    print("Shape 验证测试...")
    
    # 测试用例
    test_cases = [
        # (self_shape, other_shape, 期望是否成功, 期望 Broadcast Shape)
        ((2, 3, 4, 5), (2, 3, 4, 5), True, (2, 3, 4, 5)),
        ((2, 3, 4, 5), (1, 3, 1, 5), True, (2, 3, 4, 5)),
        ((2, 3, 4, 5), (3, 1, 5), False, None),  # 维度不匹配
        ((2, 3, 4, 5), (6, 7, 8, 9), False, None),  # Shape 不兼容
        ((1, 1, 1, 1), (2, 3, 4, 5), True, (2, 3, 4, 5)),
    ]
    
    all_passed = True
    for i, (self_shape, other_shape, expect_success, expect_shape) in enumerate(test_cases):
        success, result_shape = verify_broadcast_shape(self_shape, other_shape)
        
        if success != expect_success or result_shape != expect_shape:
            print(f"✗ 测试用例 {i+1} 失败")
            print(f"  self_shape: {self_shape}")
            print(f"  other_shape: {other_shape}")
            print(f"  期望: success={expect_success}, shape={expect_shape}")
            print(f"  实际: success={success}, shape={result_shape}")
            all_passed = False
        else:
            print(f"✓ 测试用例 {i+1} 通过")
    
    return all_passed

def main():
    """主函数"""
    print("=" * 50)
    print("Shape 和 Broadcast 验证")
    print("=" * 50)
    print()
    
    if test_shape_validation():
        print()
        print("所有 Shape 验证测试通过！")
        return 0
    else:
        print()
        print("部分 Shape 验证测试失败！")
        return 1

if __name__ == "__main__":
    sys.exit(main())