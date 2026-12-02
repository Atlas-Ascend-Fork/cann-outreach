#!/usr/bin/env python3
"""验证 add_custom 算子输出与 golden 是否一致。

用法示例：
    python3 scripts/verify_result.py --golden ./data/golden_z.bin --output ./data/output_z.bin

判定标准：float16 逐元素完全相等；同时输出 float32 视角下的最大绝对误差。
若元素个数不一致或存在不一致元素，脚本以退出码 1 结束。
"""
import argparse

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Verify add_custom output against golden data.")
    parser.add_argument("--golden", required=True, help="path of golden_z.bin")
    parser.add_argument("--output", required=True, help="path of operator output_z.bin")
    parser.add_argument("--rtol", type=float, default=0.0, help="reserved relative tolerance")
    parser.add_argument("--atol", type=float, default=0.0, help="reserved absolute tolerance")
    return parser.parse_args()


def main():
    args = parse_args()

    golden = np.fromfile(args.golden, dtype=np.float16)
    output = np.fromfile(args.output, dtype=np.float16)

    if golden.size == 0:
        raise SystemExit("[ERROR] golden 文件为空。")
    if golden.size != output.size:
        raise SystemExit(
            f"[ERROR] 元素个数不一致：golden={golden.size}, output={output.size}"
        )

    diff = np.abs(output.astype(np.float32) - golden.astype(np.float32))
    max_abs_error = float(diff.max())
    matched = int(np.count_nonzero(diff <= args.atol + args.rtol * np.abs(golden.astype(np.float32))))
    total = golden.size

    print(f"[INFO] elements : {total}")
    print(f"[INFO] matched  : {matched}/{total}")
    print(f"[INFO] max abs error (float32 view): {max_abs_error}")

    if matched != total:
        raise SystemExit("[FAIL] add_custom 输出与 golden 不一致。")
    print("[PASS] add_custom 输出与 golden 完全一致。")


if __name__ == "__main__":
    main()
