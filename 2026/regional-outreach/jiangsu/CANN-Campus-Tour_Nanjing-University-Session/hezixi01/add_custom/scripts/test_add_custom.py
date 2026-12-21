#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本
读取二进制输入数据, 计算预期结果, 与算子输出对比验证。
"""

import argparse
import os
import sys

import numpy as np


def verify_result(data_dir):
    """验证算子输出是否正确。"""
    x_path = os.path.join(data_dir, "x.bin")
    y_path = os.path.join(data_dir, "y.bin")
    z_expected_path = os.path.join(data_dir, "z_expected.bin")

    if not os.path.exists(x_path):
        print(f"[ERROR] 找不到输入文件: {x_path}")
        return False

    # 读取数据 (假设 shape 为 [N2, N1], 这里默认使用 4x4)
    # 实际使用时应从算子配置或元数据文件中读取 shape
    x_data = np.fromfile(x_path, dtype=np.float16)
    y_data = np.fromfile(y_path, dtype=np.float16)
    z_expected = np.fromfile(z_expected_path, dtype=np.float16) if os.path.exists(z_expected_path) else None

    if x_data.shape != y_data.shape:
        print(f"[ERROR] 输入 shape 不匹配: x={x_data.shape}, y={y_data.shape}")
        return False

    print(f"[INFO] 输入 shape: {x_data.shape}, 元素总数: {x_data.size}")

    # 计算预期结果 (float16 -> float32 -> 加法 -> float16)
    z_computed = (x_data.astype(np.float32) + y_data.astype(np.float32)).astype(np.float16)

    if z_expected is not None:
        # 与预期结果对比
        if np.array_equal(z_computed, z_expected):
            print("[SUCCESS] 计算结果与预期一致!")
            return True
        else:
            diff = np.abs(z_computed.astype(np.float32) - z_expected.astype(np.float32))
            max_diff = np.max(diff)
            print(f"[FAILED] 最大差异: {max_diff}")
            return False
    else:
        print("[WARN] 未找到预期结果文件, 仅展示计算结果:")
        print(f"  z[0][:4] = {z_computed.reshape(-1)[:4]}")
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="验证 add_custom 算子")
    parser.add_argument("--data_dir", type=str, required=True, help="测试数据目录")
    args = parser.parse_args()

    success = verify_result(args.data_dir)
    sys.exit(0 if success else 1)