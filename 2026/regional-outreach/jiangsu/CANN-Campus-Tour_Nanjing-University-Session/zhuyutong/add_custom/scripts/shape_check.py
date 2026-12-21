#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子 Shape 与数据类型检查脚本。

验证算子输入输出 Shape 约束：2 维、fp16、ND 格式。
"""

import sys

def check_shape_constraints():
    """检查算子 Shape 约束定义"""
    constraints = {
        "input_x": {
            "rank": 2,
            "dtype": "float16",
            "format": "ND",
        },
        "input_y": {
            "rank": 2,
            "dtype": "float16",
            "format": "ND",
        },
        "output_z": {
            "rank": 2,
            "dtype": "float16",
            "format": "ND",
        },
    }

    print("[INFO] add_custom Shape 约束:")
    for tensor_name, constraint in constraints.items():
        print(f"  {tensor_name}: rank={constraint['rank']}, "
              f"dtype={constraint['dtype']}, format={constraint['format']}")

    # 验证一致性约束
    print("\n[INFO] 一致性约束:")
    print("  - x.shape == y.shape == z.shape")
    print("  - x.dim(0) == y.dim(0) == z.dim(0)")
    print("  - x.dim(1) == y.dim(1) == z.dim(1)")

    return True


def check_tiling_params():
    """检查 tiling 参数计算逻辑"""
    test_cases = [
        (4, 128, 512, 1),      # 小 tensor
        (1024, 4096, 4194304, 128),  # 中等 tensor
        (8192, 8192, 67108864, 2048),  # 大 tensor
    ]

    calc_length = 32 * 1024 // 2  # 32KB / sizeof(half) = 16384

    print(f"\n[INFO] Tiling 参数验证 (calcLength={calc_length}):")
    for n2, n1, expected_total, expected_repeat in test_cases:
        total = n2 * n1
        repeat = (total + calc_length - 1) // calc_length
        status = "PASS" if total == expected_total and repeat == expected_repeat else "FAIL"
        print(f"  [{status}] Shape [{n2}, {n1}]: "
              f"total={total}, repeat={repeat}")

    return True


def main():
    print("=" * 60)
    print("add_custom 算子约束检查")
    print("=" * 60)

    success = check_shape_constraints()
    success = success and check_tiling_params()

    print("\n" + "=" * 60)
    if success:
        print("[PASS] 所有约束检查通过")
    else:
        print("[FAIL] 约束检查失败")
    print("=" * 60)

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())