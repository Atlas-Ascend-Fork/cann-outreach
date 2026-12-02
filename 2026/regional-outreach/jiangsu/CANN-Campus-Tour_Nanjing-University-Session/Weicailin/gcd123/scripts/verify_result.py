#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py —— 校验 NPU 算子输出 out.bin 与 golden.bin 是否一致。

用法：
    # 1) 先在 NPU 上运行算子，将每个 case 的输出存为 out.bin
    #    （与 golden.bin 同目录，float16 行主序，shape 为 broadcast 结果）
    # 2) 再执行：
    python3 verify_result.py [--data-dir scripts/data]

逐元素比对（float16 精确相等），逐 case 输出 PASS/FAIL 与汇总。
"""
import argparse
import glob
import os
import sys

import numpy as np


def verify_case(case_dir):
    """返回 (ok, mismatch_count, max_abs_diff, message)"""
    golden_path = os.path.join(case_dir, "golden.bin")
    out_path = os.path.join(case_dir, "out.bin")
    golden = np.fromfile(golden_path, dtype=np.float16)
    out = np.fromfile(out_path, dtype=np.float16)
    if golden.size != out.size:
        return False, int(abs(golden.size - out.size)), float("inf"), "size mismatch"
    n_bad = int(np.count_nonzero(golden != out))
    diff = np.abs(golden.astype(np.float64) - out.astype(np.float64))
    max_diff = float(diff.max()) if golden.size else 0.0
    return n_bad == 0, n_bad, max_diff, ""


def main():
    parser = argparse.ArgumentParser(description="Gcd123 NPU 输出校验")
    default_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    parser.add_argument("--data-dir", default=default_dir,
                        help="数据目录（默认 scripts/data）")
    args = parser.parse_args()

    case_dirs = sorted(
        d for d in glob.glob(os.path.join(args.data_dir, "*"))
        if os.path.isfile(os.path.join(d, "golden.bin"))
        and os.path.isfile(os.path.join(d, "out.bin"))
    )
    if not case_dirs:
        print(f"在 {args.data_dir} 下未找到可校验的 case（需同时存在 golden.bin 与 out.bin）。")
        print("请先运行算子并把每个 case 的输出保存为 out.bin。")
        sys.exit(2)

    failed = 0
    for d in case_dirs:
        name = os.path.basename(d)
        ok, n_bad, max_diff, msg = verify_case(d)
        if ok:
            print(f"[PASS] {name}")
        else:
            failed += 1
            print(f"[FAIL] {name}: {n_bad} 个元素不一致, max_diff={max_diff} {msg}")
    total = len(case_dirs)
    print(f"\n{total - failed}/{total} 个 case 通过")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
