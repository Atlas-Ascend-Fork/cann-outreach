#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py — 校验 add_custom 算子实际输出与 golden 是否一致

用法：
    python3 verify_result.py <N2> <N1> [实际输出bin路径]

默认读取当前目录下：
    golden_{N2}_{N1}.bin   期望结果（由 gen_data.py 生成）
    output_z_{N2}_{N1}.bin 算子实际输出
若实际输出文件名不同，通过第三个参数指定。
"""
import sys

import numpy as np


def verify(n2: int, n1: int, output_path: str) -> None:
    golden_path = f"golden_{n2}_{n1}.bin"
    try:
        golden = np.fromfile(golden_path, dtype=np.float16)
        output = np.fromfile(output_path, dtype=np.float16)
    except FileNotFoundError as e:
        print(f"[ERROR] 文件不存在: {e.filename}")
        sys.exit(2)

    if golden.size != n2 * n1 or output.size != golden.size:
        print("[ERROR] 数据长度不一致："
              f"golden={golden.size}, output={output.size}, 期望={n2 * n1}")
        sys.exit(3)

    max_diff = np.max(np.abs(golden.astype(np.float32) - output.astype(np.float32)))
    if np.allclose(golden, output, rtol=1e-3, atol=1e-3):
        print(f"[PASS] 结果一致，最大误差 {max_diff:.6f}")
        sys.exit(0)
    else:
        print(f"[FAIL] 结果不一致，最大误差 {max_diff:.6f}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python3 verify_result.py <N2> <N1> [实际输出bin路径]")
        sys.exit(2)
    n2 = int(sys.argv[1])
    n1 = int(sys.argv[2])
    output_path = sys.argv[3] if len(sys.argv) > 3 else f"output_z_{n2}_{n1}.bin"
    verify(n2, n1, output_path)
