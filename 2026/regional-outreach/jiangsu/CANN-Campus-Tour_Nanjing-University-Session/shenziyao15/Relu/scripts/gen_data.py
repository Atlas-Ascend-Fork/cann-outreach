#!/usr/bin/env python3
# 生成 Relu 算子测试数据：随机 float16 输入 x 及期望输出 golden（y = max(x, 0)）
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Generate Relu test data")
    parser.add_argument("--shape", type=int, nargs=4, default=(4, 32, 64, 128),
                        help="输入张量形状 [N4, N3, N2, N1]")
    parser.add_argument("--out-dir", type=str, default="scripts/data",
                        help="数据输出目录")
    parser.add_argument("--seed", type=int, default=0, help="随机数种子")
    args = parser.parse_args()

    np.random.seed(args.seed)
    shape = tuple(args.shape)

    # 混入正负值，覆盖 Relu 的截断与保留两个分支
    x = np.random.uniform(-10.0, 10.0, size=shape).astype(np.float16)
    golden = np.maximum(x, np.float16(0)).astype(np.float16)

    os.makedirs(args.out_dir, exist_ok=True)
    x_path = os.path.join(args.out_dir, "input_x.bin")
    y_path = os.path.join(args.out_dir, "golden_y.bin")
    x.tofile(x_path)
    golden.tofile(y_path)

    print(f"shape      : {list(shape)}")
    print(f"input  file: {x_path} ({os.path.getsize(x_path)} bytes)")
    print(f"golden file: {y_path} ({os.path.getsize(y_path)} bytes)")


if __name__ == "__main__":
    main()
