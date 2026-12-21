#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Relu 算子验证脚本
用于在 Ascend NPU 上验证算子功能
"""

import os
import sys
import numpy as np
from acl import acl
import acl_init

def init_acl():
    """初始化 ACL 环境"""
    ret = acl.acl.init()
    if ret != 0:
        print(f"ACL 初始化失败: {ret}")
        sys.exit(1)
    
    ret = acl.acl.set_device(0)
    if ret != 0:
        print(f"设置设备失败: {ret}")
        sys.exit(1)
    
    print("ACL 环境初始化成功")

def load_operator():
    """加载 Relu 算子"""
    # 这里应该加载编译好的算子模型
    # 实际部署时需要指定 .om 文件路径
    model_path = "build/lib/relu.om"
    
    if not os.path.exists(model_path):
        print(f"算子模型文件不存在: {model_path}")
        print("请先运行 build.sh 编译算子")
        sys.exit(1)
    
    print(f"加载算子模型: {model_path}")
    # 加载模型的代码...
    return model_path

def run_operator(model_path, input_data):
    """运行 Relu 算子"""
    # 创建输入输出描述
    # 执行算子推理
    # 获取输出结果
    pass

def verify_result(input_data, output_data):
    """验证算子输出结果"""
    # 计算参考结果
    expected_output = np.maximum(0, input_data)
    
    # 比较结果
    if np.allclose(output_data, expected_output, rtol=1e-3, atol=1e-3):
        print("✓ 验证通过：算子输出与参考结果一致")
        return True
    else:
        print("✗ 验证失败：算子输出与参考结果不一致")
        max_diff = np.max(np.abs(output_data - expected_output))
        print(f"  最大差异: {max_diff}")
        return False

def main():
    """主函数"""
    print("=== Relu 算子验证开始 ===")
    
    # 初始化 ACL 环境
    init_acl()
    
    # 加载算子
    model_path = load_operator()
    
    # 生成测试数据
    N4, N3, N2, N1 = 2, 3, 4, 5
    input_data = np.random.randn(N4, N3, N2, N1).astype(np.float16)
    print(f"测试数据形状: {input_data.shape}")
    print(f"测试数据类型: {input_data.dtype}")
    
    # 运行算子
    print("运行算子...")
    output_data = run_operator(model_path, input_data)
    
    # 验证结果
    print("验证结果...")
    success = verify_result(input_data, output_data)
    
    # 清理 ACL 环境
    acl.acl.finalize()
    
    print("=== Relu 算子验证完成 ===")
    return success

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"验证失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)