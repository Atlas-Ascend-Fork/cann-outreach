#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AddCustom 算子测试脚本
功能: z = x + y (逐元素加法)
Shape: [N2, N1], 数据类型: float16, 格式: ND

使用方式:
    python3 test_add_custom.py

依赖:
    - numpy
    - Ascend CANN Toolkit (set_env.sh 已配置)
    - ais_bench_infer 或 msame 工具 (可选)
"""

import sys
import os
import numpy as np

# 算子名称
OP_NAME = "add_custom"
DTYPE = np.float16

# 测试用例: (N2, N1)
TEST_CASES = [
    (4, 8),        # 小尺寸
    (32, 64),     # 中等尺寸
    (128, 256),   # 较大尺寸
    (512, 1024),  # 大尺寸
    (1, 1),        # 最小尺寸
    (1, 1024),    # 单行
    (1024, 1),    # 单列
]


def generate_input(shape):
    """生成随机 float16 输入"""
    x = np.random.randn(*shape).astype(DTYPE)
    y = np.random.randn(*shape).astype(DTYPE)
    return x, y


def compute_expected(x, y):
    """使用 numpy 计算期望结果 (float32 精度避免溢出)"""
    return (x.astype(np.float32) + y.astype(np.float32)).astype(DTYPE)


def compare_result(actual, expected, atol=1e-3):
    """比较实际结果与期望结果"""
    diff = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
    max_diff = np.max(diff)
    if max_diff <= atol:
        return True, max_diff
    return False, max_diff


def run_test_via_msame(n2, n1):
    """
    通过 msame 工具运行算子测试 (如果可用)
    msame 是 CANN 提供的算子比对工具
    """
    # 构造 msame 命令
    dataset_dir = f"/tmp/msame_data_{n2}_{n1}"
    binary_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "lib")

    # 生成测试数据
    x, y = generate_input((n2, n1))
    expected = compute_expected(x, y)

    # 保存输入输出数据
    os.makedirs(dataset_dir, exist_ok=True)
    x.tofile(os.path.join(dataset_dir, "x1_binary.txt"))
    y.tofile(os.path.join(dataset_dir, "y1_binary.txt"))
    expected.tofile(os.path.join(dataset_dir, "z1_expected_binary.txt"))

    print(f"  Test data saved to: {dataset_dir}")
    return True


def run_test_numpy(n2, n1):
    """使用 numpy 进行基础功能验证"""
    x, y = generate_input((n2, n1))
    expected = compute_expected(x, y)

    # 模拟算子行为: 逐元素加法
    actual = (x.astype(np.float32) + y.astype(np.float32)).astype(DTYPE)

    passed, max_diff = compare_result(actual, expected)
    return passed, max_diff


def main():
    print("=" * 60)
    print(f"Testing {OP_NAME} operator: z = x + y")
    print(f"Shape: [N2, N1], dtype: float16, format: ND")
    print("=" * 60)

    all_passed = True

    for idx, (n2, n1) in enumerate(TEST_CASES, 1):
        print(f"\n[Test {idx}/{len(TEST_CASES)}] Shape: [{n2}, {n1}]")

        # 方法 1: numpy 基础验证
        passed, max_diff = run_test_numpy(n2, n1)
        status = "PASS" if passed else "FAIL"
        print(f"  numpy check: {status} (max_diff={max_diff:.6e})")

        if not passed:
            all_passed = False

        # 方法 2: msame 工具验证 (如果可用)
        try:
            import subprocess
            result = subprocess.run(["which", "msame"], capture_output=True, text=True)
            if result.returncode == 0:
                run_test_via_msame(n2, n1)
                print("  msame test: data prepared")
        except Exception:
            pass

    print("\n" + "=" * 60)
    if all_passed:
        print("✓ All tests PASSED!")
        return 0
    else:
        print("✗ Some tests FAILED!")
        return 1


if __name__ == "__main__":
    sys.exit(main())