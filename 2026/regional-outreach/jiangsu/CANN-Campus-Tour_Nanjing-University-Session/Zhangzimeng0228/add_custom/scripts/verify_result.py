#!/usr/bin/env python3
# 校验算子输出 result.bin 与期望 golden.bin 是否一致
import numpy as np
import os
import sys

DTYPE = np.float16
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def main():
    result_path = os.path.join(DATA_DIR, "result.bin")
    golden_path = os.path.join(DATA_DIR, "golden.bin")

    if not os.path.exists(result_path):
        print(f"缺少算子输出文件: {result_path}")
        sys.exit(1)

    result = np.fromfile(result_path, dtype=DTYPE)
    golden = np.fromfile(golden_path, dtype=DTYPE)

    if result.shape != golden.shape:
        print(f"shape 不一致: result={result.shape}, golden={golden.shape}")
        sys.exit(1)

    if np.array_equal(result, golden):
        print("PASS: 算子输出与期望结果一致")
    else:
        max_diff = float(np.max(np.abs(result - golden)))
        print(f"FAIL: 最大误差 {max_diff}")
        sys.exit(1)


if __name__ == "__main__":
    main()
