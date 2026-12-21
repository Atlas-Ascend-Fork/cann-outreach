#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AddCustom 算子结果验证脚本
对比NPU实际输出与golden期望结果, 最大绝对误差小于阈值即认为通过。

用法:
    python3 verify_result.py <npu输出bin文件> <golden期望bin文件> [容差阈值]
默认容差阈值: 1e-2 (float16精度)
"""
import sys

import numpy as np


def main():
    if len(sys.argv) < 3:
        print("用法: python3 verify_result.py <npu输出bin文件> <golden期望bin文件> [容差阈值]")
        sys.exit(1)

    npu_file = sys.argv[1]
    golden_file = sys.argv[2]
    tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-2

    npu_out = np.fromfile(npu_file, dtype=np.float16)
    golden = np.fromfile(golden_file, dtype=np.float16)

    if npu_out.size != golden.size:
        print("[FAIL] 数据量不一致: npu=%d, golden=%d" % (npu_out.size, golden.size))
        sys.exit(1)

    max_diff = np.max(np.abs(npu_out.astype(np.float32) - golden.astype(np.float32)))
    if max_diff <= tolerance:
        print("[INFO] 最大绝对误差: %f (阈值 %f)" % (max_diff, tolerance))
        print("test pass")
        sys.exit(0)
    else:
        print("[FAIL] 最大绝对误差: %f 超过阈值 %f" % (max_diff, tolerance))
        sys.exit(1)


if __name__ == "__main__":
    main()
