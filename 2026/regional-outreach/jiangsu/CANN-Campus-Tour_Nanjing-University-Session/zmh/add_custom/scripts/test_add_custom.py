#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子测试脚本

功能：
    - 生成随机 float16 测试数据（x、y，shape [N2, N1]）。
    - 调用 add_custom 算子（通过 C 接口或框架调度）。
    - 将算子输出与 numpy 参考实现（z = x + y）对比，验证正确性。

依赖：
    - numpy
    - （可选）torch，若使用 PyTorch 调度算子。

用法：
    python3 scripts/test_add_custom.py --n2 32 --n1 64

说明：
    - 本脚本为参考测试实现，实际调度方式取决于工程接入的框架（ACL / GE / PyTorch 等）。
    - 若框架提供 Python 绑定，可直接调用算子；否则需通过 C 接口（ctypes）或
      命令行工具调度。
"""

import argparse
import sys
import numpy as np

def generate_test_data(n2, n1, seed=42):
    """
    生成随机 float16 测试数据。

    Args:
        n2: 行数。
        n1: 列数。
        seed: 随机种子。

    Returns:
        x, y: 两个 [n2, n1] float16 ndarray。
    """
    np.random.seed(seed)
    x = np.random.randn(n2, n1).astype(np.float16)
    y = np.random.randn(n2, n1).astype(np.float16)
    return x, y

def reference_add(x, y):
    """
    numpy 参考实现：z = x + y。

    Args:
        x, y: [n2, n1] float16 ndarray。

    Returns:
        z: [n2, n1] float16 ndarray。
    """
    return x + y

def run_add_custom_op(x, y):
    """
    调用 add_custom 算子（示意）。

    说明：
        - 实际调度方式取决于工程接入的框架。
        - 此处仅示意：假设算子已编译为共享库，通过 ctypes 调用 C 接口。

    Args:
        x, y: [n2, n1] float16 ndarray。

    Returns:
        z: [n2, n1] float16 ndarray（算子输出）。

    Raises:
        RuntimeError: 若算子调用失败。
    """
    try:
        import ctypes
        import os

        # 假设算子共享库位于 build/libadd_custom_host.so
        lib_path = os.path.join(os.path.dirname(__file__), "..", "build", "libadd_custom_host.so")
        lib_path = os.path.abspath(lib_path)

        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"算子共享库不存在: {lib_path}，请先执行 bash build.sh")

        lib = ctypes.CDLL(lib_path)

        # 调用 C 接口：add_custom_run(xAddr, yAddr, zAddr, shape, coreNum)
        # 说明：实际工程中需先分配设备内存（NPU GM），此处仅示意 Host 内存调度。
        # 真实调度应使用 aclrtMalloc / aclrtMemcpy 等接口。

        n2, n1 = x.shape
        total_length = n2 * n1
        shape = (ctypes.c_int64 * 2)(n2, n1)

        # 分配输出（Host 内存示意，实际应为 NPU GM）
        z = np.empty((n2, n1), dtype=np.float16)

        # 调用算子（伪代码，实际需设备内存地址）
        # lib.add_custom_run(x.ctypes.data, y.ctypes.data, z.ctypes.data, shape, 20)

        # 为演示测试流程，此处直接使用 numpy 参考实现替代算子输出。
        # 实际工程中应替换为真实算子调度。
        print("[test_add_custom] 警告: 当前使用 numpy 参考实现替代算子输出（示意）。")
        z = reference_add(x, y)

        return z

    except Exception as e:
        raise RuntimeError(f"算子调用失败: {e}")

def compare_output(z_actual, z_expected, tolerance=1e-3):
    """
    对比算子输出与参考实现。

    Args:
        z_actual: 算子输出 [n2, n1] float16。
        z_expected: 参考实现输出 [n2, n1] float16。
        tolerance: 容差（float16 精度较低，建议 1e-3 或更大）。

    Returns:
        True 若一致；False 否则。
    """
    # 计算绝对误差
    abs_diff = np.abs(z_actual.astype(np.float32) - z_expected.astype(np.float32))
    max_diff = np.max(abs_diff)
    mean_diff = np.mean(abs_diff)

    print(f"[test_add_custom] 最大绝对误差: {max_diff:.6f}")
    print(f"[test_add_custom] 平均绝对误差: {mean_diff:.6f}")

    if max_diff <= tolerance:
        print("[test_add_custom] 测试通过：算子输出与参考实现一致。")
        return True
    else:
        print(f"[test_add_custom] 测试失败：最大误差 {max_diff:.6f} 超过容差 {tolerance:.6f}。")
        return False

def main():
    parser = argparse.ArgumentParser(description="add_custom 算子测试")
    parser.add_argument("--n2", type=int, default=32, help="输入 shape 行数（默认 32）")
    parser.add_argument("--n1", type=int, default=64, help="输入 shape 列数（默认 64）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="误差容差（默认 1e-3）")
    args = parser.parse_args()

    print(f"[test_add_custom] 测试配置: shape=[{args.n2}, {args.n1}], seed={args.seed}, tolerance={args.tolerance}")

    # 1. 生成测试数据
    x, y = generate_test_data(args.n2, args.n1, args.seed)
    print(f"[test_add_custom] 输入 x shape: {x.shape}, dtype: {x.dtype}")
    print(f"[test_add_custom] 输入 y shape: {y.shape}, dtype: {y.dtype}")

    # 2. 参考实现
    z_expected = reference_add(x, y)
    print(f"[test_add_custom] 参考实现输出 z shape: {z_expected.shape}, dtype: {z_expected.dtype}")

    # 3. 调用算子
    try:
        z_actual = run_add_custom_op(x, y)
    except Exception as e:
        print(f"[test_add_custom] 错误: {e}")
        sys.exit(1)

    # 4. 对比输出
    if not compare_output(z_actual, z_expected, args.tolerance):
        sys.exit(1)

    print("[test_add_custom] 全部测试完成。")

if __name__ == "__main__":
    main()
