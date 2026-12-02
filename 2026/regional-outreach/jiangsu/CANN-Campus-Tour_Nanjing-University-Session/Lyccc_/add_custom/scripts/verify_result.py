#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
校验 add_custom 算子输出与 golden 数据的一致性。

用法:
    python3 verify_result.py <实际输出文件> <golden 文件> [容差, 默认 1e-5]

读取实际输出文件路径由执行侧脚本或用户指定, 例如:
    python3 verify_result.py ../scripts/data/result_2x16.bin ../scripts/data/golden_2x16.bin
"""

import sys
import numpy as np


def main():
    if len(sys.argv) < 3:
        print("usage: python3 verify_result.py <result.bin> <golden.bin> [rtol]")
        sys.exit(1)

    result_path = sys.argv[1]
    golden_path = sys.argv[2]
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5

    try:
        result = np.fromfile(result_path, dtype=np.float16)
        golden = np.fromfile(golden_path, dtype=np.float16)
    except FileNotFoundError as e:
        print("[ERROR] file not found: {}".format(e.filename))
        sys.exit(1)

    if result.size != golden.size:
        print("[ERROR] size mismatch: result={} golden={}".format(result.size, golden.size))
        sys.exit(1)

    diff = np.abs(result.astype(np.float32) - golden.astype(np.float32))
    rel_err = diff / (np.abs(golden.astype(np.float32)) + 1e-8)
    max_rel_err = np.max(rel_err) if result.size > 0 else 0.0

    if np.allclose(result.astype(np.float32), golden.astype(np.float32), rtol=rtol, atol=1e-8):
        print("[PASS] max relative error = {:.6e}".format(max_rel_err))
        sys.exit(0)
    else:
        print("[FAIL] max relative error = {:.6e} > {}".format(max_rel_err, rtol))
        sys.exit(1)


if __name__ == "__main__":
    main()
