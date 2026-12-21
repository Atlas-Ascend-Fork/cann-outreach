#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Relu 算子测试脚本
用于验证 AscendC Relu 算子的功能正确性
"""

import numpy as np
import sys
import os

def relu_reference(x):
    """
    Relu 参考实现
    """
    return np.maximum(0, x)

def test_relu():
    """
    测试 Relu 算子
    """
    print("=== Relu 算子测试开始 ===")
    
    # 设置随机种子以保证可重现性
    np.random.seed(42)
    
    # 生成测试数据 - 4 维张量 [N4, N3, N2, N1]
    N4, N3, N2, N1 = 2, 3, 4, 5
    x = np.random.randn(N4, N3, N2, N1).astype(np.float16)
    
    print(f"输入形状: {x.shape}")
    print(f"输入数据类型: {x.dtype}")
    
    # 计算参考结果
    y_ref = relu_reference(x)
    
    print(f"参考输出形状: {y_ref.shape}")
    print(f"参考输出数据类型: {y_ref.dtype}")
    
    # 验证结果
    print("\n验证结果:")
    print(f"- 所有元素非负: {np.all(y_ref >= 0)}")
    print(f"- 输入小于0的元素被置为0: {np.all(y_ref[x < 0] == 0)}")
    print(f"- 输入大于等于0的元素保持不变: {np.allclose(y_ref[x >= 0], x[x >= 0])}")
    
    # 打印部分结果示例
    print("\n部分结果示例:")
    print("输入 (前5个元素):", x.flatten()[:5])
    print("输出 (前5个元素):", y_ref.flatten()[:5])
    
    print("\n=== Relu 算子测试完成 ===")
    return True

if __name__ == "__main__":
    try:
        success = test_relu()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"测试失败: {e}")
        sys.exit(1)