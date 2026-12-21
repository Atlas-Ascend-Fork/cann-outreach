#!/usr/bin/env python3
"""
生成 add_custom 算子的测试输入数据 (x, y) 与期望输出 (z)。

用法:
    python3 gen_testcase.py [--n2 N2] [--n1 N1] [--out-dir DIR] [--seed SEED]

输出文件(写入 --out-dir, 默认 ./testcase):
    x.bin / y.bin / z.bin   float16 小端原始数据, shape [N2, N1], ND 连续存放
    testcase.json             元信息(shape / dtype / 文件路径), 供校验脚本读取

说明:
    - 默认 shape [4, 4] = 16 个元素, 恰好等于一个核一个 datablock 的倍数, 便于核对。
    - 可用 --n2 / --n1 指定任意 2 维 shape, 例如 --n2 3 --n1 5 (15 个元素, 非对齐场景)。
    - 数据用固定随机种子生成, 保证可复现; 期望输出 z = x + y 用 numpy 计算。
"""

import argparse
import json
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="generate add_custom test cases")
    parser.add_argument("--n2", type=int, default=4, help="行数 N2 (default: 4)")
    parser.add_argument("--n1", type=int, default=4, help="列数 N1 (default: 4)")
    parser.add_argument("--out-dir", type=str, default="testcase", help="输出目录 (default: testcase)")
    parser.add_argument("--seed", type=int, default=0, help="随机种子 (default: 0)")
    args = parser.parse_args()

    if args.n2 <= 0 or args.n1 <= 0:
        raise SystemExit("shape 各维必须为正整数")

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 生成 float16 输入, 范围 [-1, 1], 避免极端值
    x = rng.uniform(-1.0, 1.0, size=(args.n2, args.n1)).astype(np.float16)
    y = rng.uniform(-1.0, 1.0, size=(args.n2, args.n1)).astype(np.float16)
    # 期望输出: float16 逐元素加法(与 NPU 上 half 加法语义一致)
    z = (x + y).astype(np.float16)

    x.tofile(os.path.join(args.out_dir, "x.bin"))
    y.tofile(os.path.join(args.out_dir, "y.bin"))
    z.tofile(os.path.join(args.out_dir, "z.bin"))

    meta = {
        "op": "AddCustom",
        "shape": [args.n2, args.n1],
        "dtype": "float16",
        "format": "ND",
        "total_length": args.n2 * args.n1,
        "files": {"x": "x.bin", "y": "y.bin", "z": "z.bin"},
    }
    with open(os.path.join(args.out_dir, "testcase.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"testcase generated: shape=[{args.n2}, {args.n1}], total={args.n2 * args.n1}")
    print(f"output dir: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()