#!/usr/bin/env python3
"""
校验 add_custom 算子实际输出 z 与期望输出是否一致。

用法:
    python3 verify_result.py --actual z_actual.bin [--case-dir testcase] [--atol 0]

参数:
    --actual     NPU 实际输出的 float16 原始数据文件(由验证流程从设备拷回)
    --case-dir   期望数据目录(含 z.bin / testcase.json), 默认 ./testcase
    --atol     允许的绝对误差, 默认 0 (要求逐元素完全一致)

退出码: 0 表示校验通过, 1 表示不一致或文件缺失。
"""

import argparse
import json
import os
import sys

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="verify add_custom output")
    parser.add_argument("--actual", type=str, required=True, help="实际输出 z 的原始数据文件")
    parser.add_argument("--case-dir", type=str, default="testcase", help="期望数据目录")
    parser.add_argument("--atol", type=float, default=0.0, help="绝对误差容忍 (default: 0)")
    args = parser.parse_args()

    case_json = os.path.join(args.case_dir, "testcase.json")
    expected_bin = os.path.join(args.case_dir, "z.bin")
    if not os.path.isfile(case_json) or not os.path.isfile(expected_bin):
        print(f"[FAIL] 期望数据缺失: {case_json} 或 {expected_bin}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.actual):
        print(f"[FAIL] 实际输出文件缺失: {args.actual}", file=sys.stderr)
        sys.exit(1)

    with open(case_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    n2, n1 = meta["shape"]
    total = n2 * n1

    expected = np.fromfile(expected_bin, dtype=np.float16)
    actual = np.fromfile(args.actual, dtype=np.float16)

    if expected.size != total or actual.size != total:
        print(
            f"[FAIL] 元素个数不符: expected={expected.size}, actual={actual.size}, total={total}",
            file=sys.stderr,
        )
        sys.exit(1)

    # float16 比较: 统一转 float32 后做差, 避免 half 精度干扰
    diff = np.abs(expected.astype(np.float32) - actual.astype(np.float32))
    max_diff = float(np.max(diff)) if diff.size else 0.0
    mismatch = int(np.count_nonzero(diff > args.atol))

    if mismatch == 0:
        print(f"[PASS] add_custom 校验通过: shape=[{n2}, {n1}], max_diff={max_diff:g}, atol={args.atol:g}")
        sys.exit(0)

    # 打印前若干个不一致元素, 便于定位
    idx = np.nonzero(diff > args.atol)[0][:10]
    print(f"[FAIL] add_custom 校验失败: {mismatch}/{total} 个元素不一致, max_diff={max_diff:g}", file=sys.stderr)
    for i in idx:
        r, c = divmod(int(i), n1)
        print(
            f"  [{r},{c}] expected={expected[i]:.6g} actual={actual[i]:.6g} diff={diff[i]:.6g}",
            file=sys.stderr,
        )
    sys.exit(1)


if __name__ == "__main__":
    main()