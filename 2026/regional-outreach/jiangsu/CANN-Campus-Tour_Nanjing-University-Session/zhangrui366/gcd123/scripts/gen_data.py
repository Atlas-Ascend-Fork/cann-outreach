#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gcd123 测试数据生成脚本。

为每个用例生成三份二进制文件（float16、行主序、无文件头）：
    <out_dir>/<case>/self.bin     输入 self（未 broadcast，原始 shape）
    <out_dir>/<case>/other.bin    输入 other（未 broadcast，原始 shape）
    <out_dir>/<case>/golden.bin   期望输出（已 broadcast 后的 shape）
    <out_dir>/<case>/shape.json   shape / dtype / 用例名等元信息

用法：
    python3 gen_data.py                          # 生成全部内置用例到 ./data
    python3 gen_data.py --out /path/to/dir       # 指定输出目录
    python3 gen_data.py --case bc_scalar         # 只生成指定用例
    python3 gen_data.py --list                   # 列出用例名

注意：脚本生成的 bin 文件属于构建产物，用完即可删除，不应提交到仓库。
"""

import argparse
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import broadcast_shape, gcd_golden_flat, to_abs_int  # noqa: E402


# ---------------------------------------------------------------------------
# float16 打包（纯 Python，避免依赖 numpy）
# ---------------------------------------------------------------------------
def write_f16(path, values):
    """把 float 列表按 float16 小端写入文件。"""
    with open(path, "wb") as f:
        for v in values:
            f.write(struct.pack("<e", float(v)))


def read_f16(path):
    with open(path, "rb") as f:
        raw = f.read()
    n = len(raw) // 2
    return list(struct.unpack("<%de" % n, raw[:n * 2]))


# ---------------------------------------------------------------------------
# 内置用例：覆盖同 shape / 标量广播 / 逐维广播 / 全维广播 / 零值 / 大值
# ---------------------------------------------------------------------------
CASES = {
    # 名称: (self_shape, other_shape, 生成器)
    "same_shape":    ((4, 3, 2, 2), (4, 3, 2, 2), "small"),
    "bc_scalar":     ((4, 3, 2, 2), (1, 1, 1, 1), "small"),
    "bc_axis23":     ((4, 1, 2, 1), (1, 3, 1, 2), "small"),
    "bc_axis0":      ((1, 3, 4, 8), (2, 1, 1, 1), "small"),
    "bc_inner_only": ((2, 3, 4, 8), (2, 3, 4, 1), "small"),
    "bc_outer_only": ((2, 3, 4, 8), (1, 1, 4, 8), "small"),
    "zero_values":   ((2, 2, 4, 4), (1, 2, 1, 4), "zero"),
    "large_values":  ((1, 2, 8, 16), (2, 1, 1, 16), "large"),
    "fib_worst":     ((1, 1, 1, 8), (1, 1, 1, 8), "fib"),
    "big_tile":      ((2, 1, 32, 64), (1, 4, 1, 1), "small"),
}


def gen_values(kind, count, seed):
    """按用例类型生成输入数值（float，供 float16 打包）。"""
    import random
    rnd = random.Random(seed)
    if kind == "zero":
        vals = []
        for i in range(count):
            if i % 5 == 0:
                vals.append(0.0)
            elif i % 5 == 1:
                vals.append(float(rnd.randint(2, 40)))
            elif i % 5 == 2:
                vals.append(-float(rnd.randint(2, 40)))
            elif i % 5 == 3:
                vals.append(rnd.choice([0.4, 0.5, 1.5, 2.5, 2.4]))
            else:
                vals.append(float(rnd.randint(1, 12)))
        return vals
    if kind == "large":
        return [float(rnd.randint(1000, 65504)) for _ in range(count)]
    if kind == "fib":
        # Fibonacci 相邻数对：欧几里得迭代次数最多
        fib = [1, 1]
        while fib[-1] < 65504:
            fib.append(fib[-1] + fib[-2])
        fib = [v for v in fib if v <= 65504]
        return [float(fib[(i * 3) % len(fib)]) for i in range(count)]
    # 默认：小整数，兼顾非整数取整
    vals = []
    for i in range(count):
        r = rnd.random()
        if r < 0.08:
            vals.append(0.0)
        elif r < 0.16:
            vals.append(rnd.choice([0.4, 0.5, 1.5, 2.5, 3.5]))
        elif r < 0.24:
            vals.append(-float(rnd.randint(1, 30)))
        else:
            vals.append(float(rnd.randint(1, 30)))
    return vals


def prod(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def build_case(name, out_root, seed):
    self_shape, other_shape, kind = CASES[name]
    broadcast_shape(self_shape, other_shape)  # 提前校验可广播

    case_dir = os.path.join(out_root, name)
    os.makedirs(case_dir, exist_ok=True)

    self_vals = gen_values(kind, prod(self_shape), seed)
    other_vals = gen_values(kind, prod(other_shape), seed + 1000)

    # 极端值：每个用例都放入 0 与 65504，验证零值与上界
    self_vals[0] = 0.0
    other_vals[0] = 65504.0
    if len(self_vals) > 1:
        self_vals[1] = 65504.0
    if len(other_vals) > 1:
        other_vals[1] = 0.0

    write_f16(os.path.join(case_dir, "self.bin"), self_vals)
    write_f16(os.path.join(case_dir, "other.bin"), other_vals)

    golden, out_shape = gcd_golden_flat(self_vals, self_shape, other_vals, other_shape)
    write_f16(os.path.join(case_dir, "golden.bin"), golden)

    meta = {
        "case": name,
        "self_shape": list(self_shape),
        "other_shape": list(other_shape),
        "out_shape": list(out_shape),
        "dtype": "float16",
        "format": "ND",
        "num_self": len(self_vals),
        "num_other": len(other_vals),
        "num_out": len(golden),
        "self_files": ["self.bin"],
        "other_files": ["other.bin"],
        "golden_file": "golden.bin",
    }
    with open(os.path.join(case_dir, "shape.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def main():
    parser = argparse.ArgumentParser(description="生成 Gcd123 测试数据")
    parser.add_argument("--out", default=os.path.join(os.getcwd(), "data"),
                        help="输出根目录，默认 ./data")
    parser.add_argument("--case", default=None, help="只生成指定用例")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    parser.add_argument("--list", action="store_true", help="列出所有用例名")
    args = parser.parse_args()

    if args.list:
        for name, (sa, sb, kind) in CASES.items():
            print("%-14s self=%-14s other=%-14s kind=%s" % (name, sa, sb, kind))
        return 0

    targets = [args.case] if args.case else list(CASES.keys())
    if args.case and args.case not in CASES:
        print("未知用例：%s（用 --list 查看可用用例）" % args.case, file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)
    total = 0
    for idx, name in enumerate(targets):
        meta = build_case(name, args.out, args.seed + idx * 17)
        total += meta["num_out"]
        print("[gen] %-14s self=%-14s other=%-14s out=%-14s -> %s"
              % (name, tuple(meta["self_shape"]), tuple(meta["other_shape"]),
                 tuple(meta["out_shape"]), os.path.join(args.out, name)))
    print("[gen] 完成，共 %d 个用例，%d 个输出元素，输出目录：%s"
          % (len(targets), total, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
