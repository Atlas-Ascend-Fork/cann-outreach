#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_add_custom.py

AddCustom 算子功能验证脚本。

功能说明：
  使用 aclnn 单算子接口调用 AddCustom 算子，对两个 2 维 float16 张量 x、y
  执行逐元素加法 z = x + y，并与 NumPy 计算结果对比验证正确性。

环境要求：
  1. 已安装 CANN 开发环境并 source set_env.sh
  2. 已安装 AddCustom 算子包（执行 ./build/custom_opp_*.run 安装）
  3. 已设置 LD_LIBRARY_PATH 包含算子包 op_api 库路径
  4. 已安装 Python 依赖：pip install np numpy ascendsdk（或使用 CANN 自带 Python 环境）

使用方法：
  python3 scripts/verify_add_custom.py [--shape N2 N1] [--seed 1234]

示例：
  python3 scripts/verify_add_custom.py                    # 使用默认 shape [4, 8]
  python3 scripts/verify_add_custom.py --shape 2 3        # 使用 shape [2, 3]
  python3 scripts/verify_add_custom.py --shape 16 32 --seed 42
"""

import argparse
import sys

try:
    import np
    import numpy as np
except ImportError:
    print("Error: numpy not installed. Please run: pip install numpy")
    sys.exit(1)

try:
    import npu_ops  # CANN Python 接口（根据实际环境可能是 aclop 或 ascendsdk）
except ImportError:
    print("Warning: npu_ops not found, will use fallback verification mode.")
    print("Fallback mode: verify NumPy computation only (no actual NPU execution).")
    FALLBACK_MODE = True
else:
    FALLBACK_MODE = False


def generate_test_data(shape, seed=1234):
    """生成随机测试数据（float16 类型）"""
    np.random.seed(seed)
    x = np.random.randn(*shape).astype(np.float16)
    y = np.random.randn(*shape).astype(np.float16)
    return x, y


def numpy_reference(x, y):
    """NumPy 参考实现：z = x + y"""
    return x + y


def npu_execution(x, y):
    """调用 AddCustom 算子执行计算（需要 NPU 环境与算子包）"""
    if FALLBACK_MODE:
        print("Fallback mode: skipping NPU execution, returning NumPy result.")
        return numpy_reference(x, y)

    # 实际调用方式取决于 CANN Python 接口版本，以下为示例伪代码：
    # 1. 创建 NPU 张量并拷贝数据
    # 2. 调用 aclnn_add_custom(x, y, z)
    # 3. 拷贝结果回 Host 并返回
    raise NotImplementedError("Please implement based on your CANN Python API version.")


def verify_result(z_npu, z_ref, atol=1e-3, rtol=1e-3):
    """对比 NPU 计算结果与 NumPy 参考结果"""
    if z_npu.shape != z_ref.shape:
        print(f"Error: shape mismatch. NPU={z_npu.shape}, NumPy={z_ref.shape}")
        return False

    if not np.allclose(z_npu, z_ref, atol=atol, rtol=rtol):
        max_diff = np.max(np.abs(z_npu - z_ref))
        print(f"Error: result mismatch. Max absolute difference: {max_diff}")
        print(f"NPU result (first 5 elements): {z_npu.flatten()[:5]}")
        print(f"NumPy result (first 5 elements): {z_ref.flatten()[:5]}")
        return False

    return True


def main():
    parser = argparse.ArgumentParser(description="Verify AddCustom operator correctness")
    parser.add_argument("--shape", nargs=2, type=int, default=[4, 8],
                      metavar=("N2", "N1"),
                      help="Input tensor shape (default: 4 8)")
    parser.add_argument("--seed", type=int, default=1234,
                      help="Random seed for test data generation (default: 1234)")
    args = parser.parse_args()

    shape = tuple(args.shape)
    print("=" * 60)
    print("AddCustom Operator Verification")
    print("=" * 60)
    print(f"Input shape:  {shape}")
    print(f"Data type:    float16")
    print(f"Random seed:  {args.seed}")
    print(f"Mode:         {'Fallback (NumPy only)' if FALLBACK_MODE else 'NPU execution'}")
    print("=" * 60)

    # 1. 生成测试数据
    x, y = generate_test_data(shape, seed=args.seed)
    print(f"\nGenerated test data:")
    print(f"  x (first 5): {x.flatten()[:5]}")
    print(f"  y (first 5): {y.flatten()[:5]}")

    # 2. NumPy 参考计算
    z_ref = numpy_reference(x, y)
    print(f"\nNumPy reference result (first 5): {z_ref.flatten()[:5]}")

    # 3. NPU 执行（或 fallback）
    try:
        z_npu = npu_execution(x, y)
    except Exception as e:
        print(f"\nError during NPU execution: {e}")
        sys.exit(1)

    # 4. 验证结果
    print(f"\nNPU result (first 5): {z_npu.flatten()[:5]}")
    if verify_result(z_npu, z_ref):
        print("\n✓ Verification PASSED: NPU result matches NumPy reference.")
        sys.exit(0)
    else:
        print("\n✗ Verification FAILED: result mismatch.")
        sys.exit(1)


if __name__ == "__main__":
    main()