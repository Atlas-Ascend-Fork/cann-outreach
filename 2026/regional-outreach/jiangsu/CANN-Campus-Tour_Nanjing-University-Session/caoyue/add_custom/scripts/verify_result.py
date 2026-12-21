#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py - 校验 add_custom 算子输出与 golden 的一致性。

读取 NPU 端回写的 z.bin 与 scripts/gen_data.py 生成的 z_golden.bin，
按社区 fp16 精度阈值比对：
    MERE < 2^-10  且  MARE < 10 * 2^-10
其中 MERE/MARE 以 float64 计算相对/绝对误差。

用法:
    python3 scripts/verify_result.py --result-dir ./data/result --golden-dir ./data
    python3 scripts/verify_result.py --result ./data/result/z.bin --golden ./data/8x2048/z_golden.bin

退出码：0 全部通过；1 存在失败。
"""

import argparse
import os
import sys

import numpy as np

# fp16 社区精度阈值
MERE_LIMIT = 2.0 ** -10          # 平均相对误差
MARE_LIMIT = 10.0 * (2.0 ** -10)  # 最大绝对误差


def check_one(z_path: str, golden_path: str) -> bool:
    z = np.fromfile(z_path, dtype=np.float16).astype(np.float64)
    golden = np.fromfile(golden_path, dtype=np.float16).astype(np.float64)

    if z.shape != golden.shape:
        print(f"[fail] {z_path}: shape mismatch {z.shape} vs {golden.shape}")
        return False
    if z.size == 0:
        print(f"[fail] {z_path}: empty output")
        return False

    abs_err = np.abs(z - golden)
    denom = np.maximum(np.abs(golden), 1e-8)
    rel_err = abs_err / denom

    mere = float(np.mean(rel_err))
    mare = float(np.max(abs_err))
    ok = mere < MERE_LIMIT and mare < MARE_LIMIT
    tag = "pass" if ok else "fail"
    print(f"[{tag}] {os.path.basename(z_path)}: MERE={mere:.3e} MARE={mare:.3e} "
          f"(limit MERE<{MERE_LIMIT:.3e}, MARE<{MARE_LIMIT:.3e})")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="verify add_custom output vs golden")
    parser.add_argument("--result-dir", help="NPU 回写结果目录（含各形状子目录的 z.bin）")
    parser.add_argument("--golden-dir", help="golden 数据目录（gen_data.py 的输出）")
    parser.add_argument("--result", help="单个 z.bin 路径（与 --golden 配合）")
    parser.add_argument("--golden", help="单个 z_golden.bin 路径（与 --result 配合）")
    args = parser.parse_args()

    if args.result and args.golden:
        ok = check_one(args.result, args.golden)
        print("\nRESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    if not (args.result_dir and args.golden_dir):
        parser.error("需要同时提供 --result-dir/--golden-dir 或 --result/--golden")

    all_ok = True
    for case in sorted(os.listdir(args.golden_dir)):
        golden_path = os.path.join(args.golden_dir, case, "z_golden.bin")
        result_path = os.path.join(args.result_dir, case, "z.bin")
        if not os.path.isfile(golden_path):
            continue
        if not os.path.isfile(result_path):
            print(f"[fail] {result_path}: 结果文件不存在（算子未运行或未回写？）")
            all_ok = False
            continue
        all_ok = check_one(result_path, golden_path) and all_ok

    print("\nRESULT:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())