#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 算子实际输出与参考结果是否一致。

用法：
  python3 verify_result.py                # 默认比较 scripts/output.bin 与 scripts/golden.bin
  python3 verify_result.py <output.bin>   # 显式指定实际输出文件

校验通过打印 PASS 并返回 0，否则打印 FAIL 并返回 1。
"""
import os
import sys

import numpy as np

# 与算子约定的测试 shape：二维 [N2, N1]，float16，ND
SHAPE = (16, 128)
DT = np.float16
# float16 精度下的相对容差
REL_TOL = 1e-3
ABS_TOL = 1e-3


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    golden_path = os.path.join(script_dir, "golden.bin")
    actual_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(script_dir, "output.bin")

    if not os.path.exists(golden_path):
        print(f"FAIL: 找不到参考结果 {golden_path}，请先运行 python3 gen_data.py")
        return 1
    if not os.path.exists(actual_path):
        print(f"FAIL: 找不到实际输出 {actual_path}，请先执行算子并保存输出")
        return 1

    golden = np.fromfile(golden_path, dtype=DT).reshape(SHAPE)
    actual = np.fromfile(actual_path, dtype=DT).reshape(SHAPE)

    diff = np.abs(actual.astype(np.float32) - golden.astype(np.float32))
    ref = np.abs(golden.astype(np.float32))
    ok = np.allclose(actual.astype(np.float32), golden.astype(np.float32),
                     rtol=REL_TOL, atol=ABS_TOL)

    print(f"最大绝对误差: {diff.max():.6f}")
    print(f"平均绝对误差: {diff.mean():.6f}")
    if ok:
        print("PASS: 实际输出与参考结果一致")
        return 0
    print("FAIL: 实际输出与参考结果不一致")
    return 1


if __name__ == "__main__":
    sys.exit(main())
