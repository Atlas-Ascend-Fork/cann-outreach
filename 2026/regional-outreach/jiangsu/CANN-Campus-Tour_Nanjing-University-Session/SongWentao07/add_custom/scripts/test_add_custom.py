#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子功能测试脚本

该脚本用于验证 add_custom 算子的正确性：
1. 生成随机测试数据
2. 在 NPU 上执行算子计算
3. 与 CPU 参考结果对比
4. 输出测试结果

使用方法:
    python3 test_add_custom.py [--device <npu_id>] [--shape <N2> <N1>] [--dtype float16]
"""

import argparse
import sys
import os
import numpy as np

# 添加 CANN 相关路径
try:
    import acl
    from npu_bridge.estimator import npu_impl
except ImportError:
    print("错误：未找到 Ascend CL 或 NPU Bridge 环境")
    print("请确保已安装 CANN 工具包并配置环境变量")
    sys.exit(1)


def generate_test_data(shape, dtype=np.float16):
    """
    生成测试数据
    
    Args:
        shape: 张量形状 (N2, N1)
        dtype: 数据类型
    
    Returns:
        x, y: 两个随机输入张量
    """
    x = np.random.rand(*shape).astype(dtype)
    y = np.random.rand(*shape).astype(dtype)
    return x, y


def cpu_reference(x, y):
    """
    CPU 参考实现：z = x + y
    
    Args:
        x, y: 输入张量
    
    Returns:
        z: 输出张量
    """
    return (x + y).astype(x.dtype)


def compare_results(z_npu, z_cpu, rtol=1e-3, atol=1e-3):
    """
    对比 NPU 结果和 CPU 参考结果
    
    Args:
        z_npu: NPU 计算结果
        z_cpu: CPU 参考结果
        rtol: 相对误差容忍度
        atol: 绝对误差容忍度
    
    Returns:
        bool: 是否通过测试
    """
    if not np.allclose(z_npu, z_cpu, rtol=rtol, atol=atol):
        max_diff = np.max(np.abs(z_npu - z_cpu))
        print(f"错误：结果不匹配，最大差异 = {max_diff}")
        return False
    
    print("✓ 结果验证通过")
    return True


def run_npu_inference(x, y, device_id=0):
    """
    在 NPU 上执行算子推理
    
    Args:
        x, y: 输入张量
        device_id: NPU 设备 ID
    
    Returns:
        z: NPU 计算结果
    """
    # 1. 初始化 ACL 资源
    acl_init(acl.init_config)
    
    # 2. 创建 session
    session = acl.create_session()
    session.set_device_id(device_id)
    
    # 3. 准备输入数据
    x_acl = acl.create_data(x, acl_format="ND")
    y_acl = acl.create_data(y, acl_format="ND")
    
    # 4. 执行推理
    result = session.run([x_acl, y_acl])
    
    # 5. 获取输出结果
    z_acl = result[0]
    z = acl.get_data(z_acl)
    
    # 6. 清理资源
    acl.destroy_data(x_acl)
    acl.destroy_data(y_acl)
    acl.destroy_data(z_acl)
    session.close()
    acl.finalize()
    
    return z


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='add_custom 算子测试')
    parser.add_argument('--device', type=int, default=0, help='NPU 设备 ID')
    parser.add_argument('--shape', type=int, nargs=2, default=[32, 64], 
                        metavar=('N2', 'N1'), help='输入张量形状')
    parser.add_argument('--dtype', type=str, default='float16', 
                        choices=['float16', 'float32'], help='数据类型')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--rtol', type=float, default=1e-3, help='相对误差容忍度')
    parser.add_argument('--atol', type=float, default=1e-3, help='绝对误差容忍度')
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    
    # 确定数据类型
    dtype_map = {'float16': np.float16, 'float32': np.float32}
    dtype = dtype_map[args.dtype]
    
    # 生成测试数据
    shape = tuple(args.shape)
    print(f"测试配置:")
    print(f"  设备 ID: {args.device}")
    print(f"  Shape: {shape}")
    print(f"  数据类型: {args.dtype}")
    print(f"  随机种子: {args.seed}")
    print()
    
    print("生成测试数据...")
    x, y = generate_test_data(shape, dtype)
    
    print("执行 CPU 参考计算...")
    z_cpu = cpu_reference(x, y)
    
    print(f"在 NPU 设备 {args.device} 上执行算子...")
    try:
        z_npu = run_npu_inference(x, y, args.device)
    except Exception as e:
        print(f"错误：NPU 推理失败 - {e}")
        sys.exit(1)
    
    print("验证结果...")
    if not compare_results(z_npu, z_cpu, args.rtol, args.atol):
        sys.exit(1)
    
    print("\n" + "="*50)
    print("测试通过！")
    print("="*50)


if __name__ == '__main__':
    main()