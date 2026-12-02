#!/usr/bin/env python3
# 校验算子输出结果与 golden 数据的一致性
import numpy as np
import os
import sys

def main():
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    output_path = os.path.join(data_dir, "output_z.bin")
    golden_path = os.path.join(data_dir, "golden.bin")

    if not (os.path.exists(output_path) and os.path.exists(golden_path)):
        print("ERROR: 缺少 output_z.bin 或 golden.bin，请先生成数据并运行算子")
        sys.exit(1)

    output = np.fromfile(output_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)

    if output.shape != golden.shape:
        print(f"ERROR: 形状不一致 output={output.shape}, golden={golden.shape}")
        sys.exit(1)

    diff = np.abs(output.astype(np.float32) - golden.astype(np.float32))
    max_diff = diff.max()
    if max_diff < 1e-3:
        print(f"PASS: max_diff = {max_diff}")
    else:
        print(f"FAIL: max_diff = {max_diff}")
        sys.exit(1)

if __name__ == "__main__":
    main()
