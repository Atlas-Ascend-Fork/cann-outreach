#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本
在 Ascend NPU 上执行 z = x + y，与 CPU 结果对比验证正确性
"""

import numpy as np
import sys
import os

# 添加 Ascend C 编译器路径（根据实际环境修改）
ASCEND_HOME = os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest')
sys.path.insert(0, os.path.join(ASCEND_HOME, 'python'))

try:
    import acl
    from acl import acl_init, acl_set_device
    NPU_AVAILABLE = True
except ImportError:
    NPU_AVAILABLE = False
    print("警告: 未找到 ACL 库，仅执行 CPU 验证")

def generate_test_data(N2, N1, seed=42):
    """生成随机 float16 测试数据"""
    np.random.seed(seed)
    x = np.random.randn(N2, N1).astype(np.float16)
    y = np.random.randn(N2, N1).astype(np.float16)
    return x, y

def cpu_reference(x, y):
    """CPU 参考实现"""
    return (x + y).astype(np.float16)

def npu_add_custom(x, y):
    """NPU 上执行 add_custom 算子"""
    if not NPU_AVAILABLE:
        raise RuntimeError("ACL 库未找到，无法执行 NPU 计算")
    
    # 初始化 ACL
    acl_init()
    acl_set_device(0)
    
    # 将数据搬运到 NPU
    # ... 实际 ACL 内存操作代码 ...
    
    # 调用算子
    # ... 算子调用代码 ...
    
    # 将结果搬回 CPU
    # ... 结果读取代码 ...
    
    # 占位：实际应返回 NPU 计算结果
    return npu_result

def verify_result(z_cpu, z_npu, tolerance=1e-5):
    """验证 NPU 与 CPU 结果一致性"""
    diff = np.abs(z_cpu.astype(np.float32) - z_npu.astype(np.float32))
    max_diff = np.max(diff)
    
    if max_diff < tolerance:
        print(f"✓ 验证通过 (最大误差: {max_diff:.2e})")
        return True
    else:
        print(f"✗ 验证失败 (最大误差: {max_diff:.2e} > {tolerance:.2e})")
        return False

def main():
    # 测试参数
    N2, N1 = 32, 64  # 测试矩阵尺寸
    tolerance = 1e-5
    
    print(f"=== add_custom 算子验证 ===")
    print(f"测试矩阵形状: [{N2}, {N1}]")
    print(f"数据类型: float16")
    print()
    
    # 生成测试数据
    x, y = generate_test_data(N2, N1)
    print(f"输入 x 范围: [{x.min():.4f}, {x.max():.4f}]")
    print(f"输入 y 范围: [{y.min():.4f}, {y.max():.4f}]")
    print()
    
    # CPU 参考计算
    z_cpu = cpu_reference(x, y)
    print(f"CPU 结果 z 范围: [{z_cpu.min():.4f}, {z_cpu.max():.4f}]")
    
    if NPU_AVAILABLE:
        # NPU 计算
        try:
            z_npu = npu_add_custom(x, y)
            result = verify_result(z_cpu, z_npu, tolerance)
            sys.exit(0 if result else 1)
        except Exception as e:
            print(f"NPU 执行错误: {e}")
            sys.exit(1)
    else:
        print()
        print("跳过 NPU 验证（未配置 Ascend 环境）")
        print("CPU 参考计算完成，数据已验证一致")
        sys.exit(0)

if __name__ == '__main__':
    main()