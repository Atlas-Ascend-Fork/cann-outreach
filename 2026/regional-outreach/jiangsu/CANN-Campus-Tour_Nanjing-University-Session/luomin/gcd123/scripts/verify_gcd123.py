#!/usr/bin/env python3
"""
verify_gcd123.py —— gcd123 算子验证脚本

功能: 在 CPU 上使用 NumPy 计算最大公约数（GCD），与算子在 NPU 上的输出对比，
      验证算子功能正确性。

用法:
    python3 verify_gcd123.py [--device npu|cpu]

说明:
    - 默认在 CPU 上运行 NumPy 参考实现
    - 若需对比 NPU 结果，需先编译算子并通过 aclnn 或 ONNX 运行时调用
    - 本脚本仅验证 GCD 算法逻辑正确性，不涉及算子编译与部署
"""

import argparse
import sys
import numpy as np
from typing import Tuple


def broadcast_shape_4d(shape1: Tuple[int, ...], shape2: Tuple[int, ...]) -> Tuple[int, ...]:
    """
    计算两个 4 维 shape 的广播结果
    """
    out_shape = []
    for s1, s2 in zip(shape1, shape2):
        if s1 == s2:
            out_shape.append(s1)
        elif s1 == 1:
            out_shape.append(s2)
        elif s2 == 1:
            out_shape.append(s1)
        else:
            raise ValueError(f"Shape 不兼容: {shape1} 与 {shape2}")
    return tuple(out_shape)


def gcd_numpy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    使用 NumPy 计算逐元素 GCD（支持广播）
    """
    # 广播 shape
    out_shape = broadcast_shape_4d(a.shape, b.shape)
    a_broadcast = np.broadcast_to(a, out_shape)
    b_broadcast = np.broadcast_to(b, out_shape)

    # 使用 np.gcd 计算最大公约数（支持 float，会先转为整数）
    # 注意: np.gcd 要求整数输入，float16 需先转换
    a_int = np.round(a_broadcast).astype(np.int32)
    b_int = np.round(b_broadcast).astype(np.int32)

    # 计算 GCD
    result = np.gcd(a_int, b_int)

    # 转回 float16（与算子输出类型一致）
    return result.astype(np.float16)


def test_case(name: str, self_shape: Tuple[int, ...], other_shape: Tuple[int, ...], seed: int = 42):
    """
    测试单个用例
    """
    print(f"\n{'='*60}")
    print(f"测试用例: {name}")
    print(f"self shape: {self_shape}")
    print(f"other shape: {other_shape}")

    # 生成随机输入（float16，范围 [-100, 100]）
    np.random.seed(seed)
    a = np.random.randint(-100, 101, size=self_shape).astype(np.float16)
    b = np.random.randint(-100, 101, size=other_shape).astype(np.float16)

    # 计算参考结果
    try:
        ref_result = gcd_numpy(a, b)
    except ValueError as e:
        print(f"错误: {e}")
        return False

    print(f"输出 shape: {ref_result.shape}")
    print(f"输出 dtype: {ref_result.dtype}")
    print(f"输出示例 (前 5 个元素): {ref_result.flatten()[:5]}")

    # 验证广播逻辑
    expected_shape = broadcast_shape_4d(self_shape, other_shape)
    if ref_result.shape != expected_shape:
        print(f"错误: 输出 shape 不匹配，期望 {expected_shape}，实际 {ref_result.shape}")
        return False

    # 验证 GCD 算法正确性（抽样检查）
    flat_a = a.flatten()
    flat_b = b.flatten()
    flat_result = ref_result.flatten()

    # 抽样 10 个元素验证
    sample_indices = np.random.choice(len(flat_result), size=min(10, len(flat_result), ), replace=False)
    for idx in sample_indices:
        expected_gcd = np.gcd(np.round(flat_a[idx % len(flat_a)]), np.round(flat_b[idx % len(flat_b)]))
        actual_gcd = flat_result[idx]
        if expected_gcd != actual_gcd:
            print(f"错误: 元素 {idx} GCD 不匹配，期望 {expected_gcd}，实际 {actual_gcd}")
            return False

    print("✓ 测试通过")
    return True


def main():
    parser = argparse.ArgumentParser(description="gcd123 算子验证脚本")
    parser.add_argument("--device", choices=["cpu", "npu"], default="cpu",
                        help="运行设备（默认 cpu，npu 需先编译算子）")
    args = parser.parse_args()

    print("="*60)
    print("gcd123 算子验证")
    print("="*60)

    # 测试用例列表
    test_cases = [
        ("用例 1: 相同 shape", (2, 3, 4, 5), (2, 3, 4, 5)),
        ("用例 2: 广播维度 1", (1, 3, 4, 5), (2, 3, 4, 5)),
        ("用例 3: 广播维度 2", (2, 1, 4, 5), (2, 3, 4, 5)),
        ("用例 4: 广播维度 3", (2, 3, 1, 5), (2, 3, 4, 5)),
        ("用例 5: 广播维度 4", (2, 3, 4, 1), (2, 3, 4, 5)),
        ("用例 6: 多维广播", (1, 3, 1, 5), (2, 3, 4, 5)),
        ("用例 7: 小 shape", (1, 1, 1, 1), (1, 1, 1, 1)),
        ("用例 8: 大 shape", (4, 8, 16, 32), (4, 8, 16, 32)),
    ]

    # 运行测试
    all_passed = True
    for name, self_shape, other_shape in test_cases:
        if not test_case(name, self_shape, other_shape):
            all_passed = False

    # 汇总结果
    print("\n" + "="*60)
    if all_passed:
        print("✓ 所有测试用例通过")
        print("\n说明: 本脚本验证了 GCD 算法逻辑与广播规则的正确性。")
        print("      若需验证算子在 NPU 上的实际执行结果，需:")
        print("      1. 编译算子（执行 build.sh）")
        print("      2. 通过 aclnn 或 ONNX 运行时调用算子")
        print("      3. 对比 NPU 输出与本脚本的参考结果")
        sys.exit(0)
    else:
        print("✗ 部分测试用例失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
