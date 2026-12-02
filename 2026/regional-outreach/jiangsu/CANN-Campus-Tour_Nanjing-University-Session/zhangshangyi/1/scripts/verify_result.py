#!/usr/bin/env python3
# coding=utf-8
"""校验 add_custom 算子 NPU 输出与 golden 真值是否一致（float16）。

用法：python3 scripts/verify_result.py <output.bin> <golden.bin>

判定：逐元素 np.isclose(rtol=1e-3, atol=1e-3) 的不一致元素比例
     <= error_tol(1e-3) 时判定通过，打印 "test pass"，否则退出码为 1。
"""
import sys

import numpy as np

RELATIVE_TOL = 1e-3
ABSOLUTE_TOL = 1e-3
ERROR_TOL = 1e-3
MAX_PRINT = 100  # 最多打印的不一致元素条数


def verify_result(output_path, golden_path):
    output = np.fromfile(output_path, dtype=np.float16).reshape(-1)
    golden = np.fromfile(golden_path, dtype=np.float16).reshape(-1)

    if output.size != golden.size:
        print("[ERROR] element count mismatch: output={}, golden={}".format(
            output.size, golden.size))
        return False

    close = np.isclose(output, golden, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL,
                       equal_nan=True)
    diff_indexes = np.where(~close)[0]
    for i, index in enumerate(diff_indexes):
        if i >= MAX_PRINT:
            print("... (more mismatches omitted)")
            break
        expected = float(golden[index])
        actual = float(output[index])
        denom = abs(expected) if expected != 0 else 1.0
        print("data index: %06d, expected: %.9f, actual: %.9f, rdiff: %.6f" % (
            index, expected, actual, abs(actual - expected) / denom))

    error_ratio = float(diff_indexes.size) / float(golden.size)
    print("error ratio: %.6f, tolerance: %.6f, total elements: %d" % (
        error_ratio, ERROR_TOL, golden.size))
    return error_ratio <= ERROR_TOL


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 scripts/verify_result.py <output.bin> <golden.bin>")
        return 1
    try:
        passed = verify_result(sys.argv[1], sys.argv[2])
    except Exception as exc:  # noqa: BLE001 - 脚本需给出清晰失败原因
        print("[ERROR] {}".format(exc))
        return 1
    if not passed:
        print("[ERROR] result error: add_custom verification failed")
        return 1
    print("test pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
