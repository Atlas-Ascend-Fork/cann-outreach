#!/usr/bin/env python3
"""比对设备输出与 golden 结果，判定 AddCustom 算子的数值正确性。

判定标准（逐元素）：|z - golden| <= atol + rtol * |golden|

float16 单次加法的舍入误差量级约为 1e-3（1.0 附近数据的 2^-11 ≈ 4.9e-4），
默认 atol = rtol = 1e-3 足以覆盖；如需更严格可传 --atol/--rtol 收紧。

用法：
    python3 scripts/verify_output.py build_out/data/output_z.bin build_out/data/golden_z.bin
    python3 scripts/verify_output.py out.bin golden_z.bin --meta build_out/data/meta.json

退出码：0 通过；1 不通过或输入非法。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

BIN_DTYPE = np.dtype("<f2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify AddCustom output against golden data")
    parser.add_argument("output", help="设备输出文件（float16 小端）")
    parser.add_argument("golden", help="golden 结果文件（float16 小端）")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对容差（默认 1e-3）")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对容差（默认 1e-3）")
    parser.add_argument("--meta", default="", help="可选：gen_test_data.py 生成的 meta.json，用于校验元素数")
    parser.add_argument("--max-print", type=int, default=5, help="最多打印几个不匹配样本（默认 5）")
    return parser.parse_args()


def load(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"文件不存在: {path}")
    return np.fromfile(path, dtype=BIN_DTYPE)


def main() -> int:
    args = parse_args()

    try:
        got = load(args.output)
        exp = load(args.golden)
    except FileNotFoundError as err:
        print(f"[ERROR] {err}")
        return 1

    if got.size != exp.size:
        print(f"[ERROR] 元素数不一致: 输出 {got.size} 个，golden {exp.size} 个")
        print("        常见原因：输出文件为空（Kernel 未真正执行）或 shape 传错")
        return 1

    if args.meta:
        try:
            with open(args.meta, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
        except (OSError, json.JSONDecodeError) as err:
            print(f"[ERROR] 读取 meta.json 失败: {err}")
            return 1
        if int(meta.get("elements", -1)) != int(exp.size):
            print(f"[ERROR] meta.json 声明 {meta.get('elements')} 个元素，实际 {exp.size} 个，数据不是同一批")
            return 1

    got32 = got.astype(np.float32)
    exp32 = exp.astype(np.float32)

    if np.isnan(got32).any():
        print(f"[WARN] 输出中有 {int(np.isnan(got32).sum())} 个 NaN，请检查输入数据与 Kernel 计算")

    abs_diff = np.abs(got32 - exp32)
    tol = args.atol + args.rtol * np.abs(exp32)
    bad_mask = abs_diff > tol
    bad_count = int(bad_mask.sum())

    print(f"[INFO] 元素数        : {exp.size}")
    print(f"[INFO] 最大绝对误差  : {float(abs_diff.max()) if abs_diff.size else 0.0:.6e}")
    print(f"[INFO] 平均绝对误差  : {float(abs_diff.mean()) if abs_diff.size else 0.0:.6e}")
    print(f"[INFO] 容差          : atol={args.atol}, rtol={args.rtol}")
    print(f"[INFO] 不匹配元素数  : {bad_count}")

    if bad_count > 0:
        idx = np.flatnonzero(bad_mask)[: max(1, args.max_print)]
        print("[ERROR] 精度校验未通过，前若干个不匹配样本（按行优先展平后的下标）：")
        for i in idx:
            print(f"        index={int(i)}  got={float(got32[i]):.6f}  "
                  f"golden={float(exp32[i]):.6f}  diff={float(abs_diff[i]):.6e}")
        print("        排查顺序：① 输入 bin 是否与 shape 匹配 ② tiling 的核间切分是否有重叠/遗漏"
              " ③ 尾块长度是否被截断")
        return 1

    print("[INFO] 精度校验通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
