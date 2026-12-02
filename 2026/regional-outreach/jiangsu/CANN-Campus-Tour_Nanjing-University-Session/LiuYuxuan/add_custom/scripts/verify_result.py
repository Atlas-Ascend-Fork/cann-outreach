#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py
校验 add_custom 算子输出结果 z 与 golden 期望结果是否一致。
"""

import numpy as np
import sys
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def verify():
    golden_path = os.path.join(DATA_DIR, "golden.bin")
    z_path = os.path.join(DATA_DIR, "z.bin")
    for p in (golden_path, z_path):
        if not os.path.exists(p):
            print(f"错误：缺少文件 {p}，请先生成数据并运行算子。")
            sys.exit(1)

    golden = np.fromfile(golden_path, dtype=np.float16)
    z = np.fromfile(z_path, dtype=np.float16)

    if golden.size != z.size:
        print(f"错误：元素数不一致 golden={golden.size}, z={z.size}")
        sys.exit(1)

    if np.allclose(z, golden, rtol=1e-3, atol=1e-3):
        print("验证通过：算子输出与期望结果一致 (z = x + y)。")
        sys.exit(0)
    else:
        diff = np.max(np.abs(z - golden))
        print(f"验证失败：最大误差 {diff}")
        sys.exit(1)


if __name__ == "__main__":
    verify()
