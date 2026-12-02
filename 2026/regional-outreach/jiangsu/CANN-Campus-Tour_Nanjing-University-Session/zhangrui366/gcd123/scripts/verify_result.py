#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gcd123 输出校验脚本。

把算子实际输出（float16 二进制）与黄金输出逐元素比对。
由于 Gcd 的结果是整数且 float16 在 [0, 65504] 内可精确表示，本算子应做到
**逐位相等**；因此默认容差为 0。

用法：
    python3 verify_result.py <output.bin> <golden.bin>
    python3 verify_result.py --dir <data_root>            # 扫描目录下所有用例
    python3 verify_result.py <out.bin> <golden.bin> --tol 0

退出码：0 全部一致；1 存在不一致 / 文件缺失。
"""

import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_data import read_f16  # noqa: E402


def compare(out_vals, gold_vals, tol=0.0, max_print=8):
    """逐元素比较，返回 (是否通过, 报告字符串)。"""
    lines = []
    if len(out_vals) != len(gold_vals):
        return False, "元素个数不一致：output=%d, golden=%d" % (len(out_vals), len(gold_vals))

    bad = []
    for i, (o, g) in enumerate(zip(out_vals, gold_vals)):
        if o != o or g != g:  # NaN
            if not (o != o and g != g):
                bad.append((i, o, g))
            continue
        if abs(o - g) > tol:
            bad.append((i, o, g))

    if not bad:
        lines.append("PASS：%d 个元素全部一致（容差 %g）" % (len(out_vals), tol))
        return True, "\n".join(lines)

    lines.append("FAIL：%d / %d 个元素不一致（容差 %g）" % (len(bad), len(out_vals), tol))
    for i, o, g in bad[:max_print]:
        lines.append("  [%d] output=%s golden=%s" % (i, o, g))
    if len(bad) > max_print:
        lines.append("  ... 其余 %d 个不一致项略" % (len(bad) - max_print))
    return False, "\n".join(lines)


def verify_pair(out_path, gold_path, tol=0.0):
    if not os.path.isfile(out_path):
        return False, "输出文件不存在：%s" % out_path
    if not os.path.isfile(gold_path):
        return False, "黄金文件不存在：%s" % gold_path
    out_vals = read_f16(out_path)
    gold_vals = read_f16(gold_path)
    return compare(out_vals, gold_vals, tol)


def verify_dir(root, tol=0.0):
    """扫描 <root>/<case>/ 下的 output.bin 与 golden.bin。"""
    cases = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if not cases:
        print("目录下没有用例：%s" % root)
        return 1
    failed = 0
    for case in cases:
        out_path = os.path.join(root, case, "output.bin")
        gold_path = os.path.join(root, case, "golden.bin")
        ok, msg = verify_pair(out_path, gold_path, tol)
        print("[%-14s] %s" % (case, msg.replace("\n", "\n" + " " * 17)))
        if not ok:
            failed += 1
    print("\n合计 %d 个用例，通过 %d，失败 %d" % (len(cases), len(cases) - failed, failed))
    return 0 if failed == 0 else 1


def main():
    parser = argparse.ArgumentParser(description="校验 Gcd123 输出")
    parser.add_argument("files", nargs="*", help="<output.bin> <golden.bin>")
    parser.add_argument("--dir", default=None, help="按目录批量校验所有用例")
    parser.add_argument("--tol", type=float, default=0.0, help="绝对容差，默认 0（要求逐位相等）")
    args = parser.parse_args()

    if args.dir:
        return verify_dir(args.dir, args.tol)
    if len(args.files) != 2:
        parser.print_help()
        return 1
    ok, msg = verify_pair(args.files[0], args.files[1], args.tol)
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
