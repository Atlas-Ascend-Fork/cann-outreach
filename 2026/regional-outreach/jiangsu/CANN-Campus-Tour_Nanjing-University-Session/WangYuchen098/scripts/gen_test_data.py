#!/usr/bin/env python3
"""生成 AddCustom 算子的测试输入、golden 结果与 atc 单算子描述文件。

输出文件（默认目录 build_out/data）：
    input_x.bin               输入 x，float16 小端，按 [N2, N1] 行优先连续存放
    input_y.bin               输入 y，同上
    golden_z.bin              golden 结果 z = x + y，float16 小端
    meta.json                 本次数据的形状 / 类型 / 元素数，供 verify_output.py 校验
    add_custom_singleop.json  atc --singleop 用的算子描述文件

用法：
    python3 scripts/gen_test_data.py --n2 32 --n1 64 --outdir build_out/data
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

# float16 小端：与 Ascend 设备的字节序一致，直接 tofile 即可被设备按原值解读
BIN_DTYPE = np.dtype("<f2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate test data for the AddCustom operator (z = x + y)")
    parser.add_argument("--n2", type=int, default=32, help="第 0 维长度 N2（默认 32）")
    parser.add_argument("--n1", type=int, default=64, help="第 1 维长度 N1（默认 64）")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子（默认 2026）")
    parser.add_argument("--low", type=float, default=-1.0, help="取值下界（默认 -1.0）")
    parser.add_argument("--high", type=float, default=1.0, help="取值上界（默认 1.0）")
    parser.add_argument("--outdir", default="build_out/data", help="输出目录（默认 build_out/data）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.n2 <= 0 or args.n1 <= 0:
        print("[ERROR] N2 / N1 必须为正整数")
        return 1

    rng = np.random.default_rng(args.seed)
    shape = (args.n2, args.n1)
    x = rng.uniform(args.low, args.high, size=shape).astype(BIN_DTYPE)
    y = rng.uniform(args.low, args.high, size=shape).astype(BIN_DTYPE)

    # golden：float16 的两个操作数在 float32 中相加是精确的（无中间舍入），
    # 再一次性舍入回 float16，与 AI Core 上 fp16 逐元素加法的舍入结果一致。
    z = (x.astype(np.float32) + y.astype(np.float32)).astype(BIN_DTYPE)

    out_dir = os.path.abspath(args.outdir)
    os.makedirs(out_dir, exist_ok=True)

    x.tofile(os.path.join(out_dir, "input_x.bin"))
    y.tofile(os.path.join(out_dir, "input_y.bin"))
    z.tofile(os.path.join(out_dir, "golden_z.bin"))

    meta = {
        "op": "AddCustom",
        "formula": "z = x + y",
        "dtype": "float16",
        "format": "ND",
        "shape": [args.n2, args.n1],
        "elements": int(args.n2 * args.n1),
        "bytes_per_tensor": int(args.n2 * args.n1 * 2),
        "seed": args.seed,
        "range": [args.low, args.high],
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)

    # atc --singleop 的算子描述：shape / dtype / format 必须与算子原型一致
    singleop = {
        "op": "AddCustom",
        "input_desc": [
            {"format": "ND", "shape": [args.n2, args.n1], "type": "float16"},
            {"format": "ND", "shape": [args.n2, args.n1], "type": "float16"},
        ],
        "output_desc": [
            {"format": "ND", "shape": [args.n2, args.n1], "type": "float16"},
        ],
    }
    with open(os.path.join(out_dir, "add_custom_singleop.json"), "w", encoding="utf-8") as fp:
        json.dump(singleop, fp, ensure_ascii=False, indent=2)

    print(f"[INFO] 形状 [N2, N1] = [{args.n2}, {args.n1}]，共 {meta['elements']} 个元素，"
          f"单个张量 {meta['bytes_per_tensor']} 字节")
    print(f"[INFO] 输出目录: {out_dir}")
    print(f"       input_x.bin / input_y.bin / golden_z.bin / meta.json / add_custom_singleop.json")
    print(f"[INFO] 抽样: x[0,0]={x[0, 0]:.4f}  y[0,0]={y[0, 0]:.4f}  z[0,0]={z[0, 0]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
