#!/usr/bin/env python3
"""校验 add_custom 算子输出与期望结果是否一致。

用法:
    python3 verify_result.py --golden ./data/golden.bin --result ./data/result.bin
"""
import argparse
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="校验 add_custom 输出结果")
    parser.add_argument("--golden", required=True, help="期望输出 golden.bin 路径")
    parser.add_argument("--result", required=True, help="算子实际输出 result.bin 路径")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差容限")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差容限")
    args = parser.parse_args()

    if not os.path.exists(args.result):
        print(f"[ERROR] 结果文件不存在: {args.result}")
        sys.exit(1)

    golden = np.fromfile(args.golden, dtype=np.float16)
    result = np.fromfile(args.result, dtype=np.float16)

    if golden.size != result.size:
        print(f"[ERROR] 数据长度不一致: golden={golden.size}, result={result.size}")
        sys.exit(1)

    if np.allclose(result, golden, rtol=args.rtol, atol=args.atol):
        print("Verify passed")
        sys.exit(0)

    diff = np.abs(result.astype(np.float32) - golden.astype(np.float32))
    print(f"[ERROR] 校验失败: 最大误差 {diff.max():.6f}")
    sys.exit(1)


if __name__ == "__main__":
    main()
