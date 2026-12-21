#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 的测试输入与 golden 输出。

输出文件均为小端 float16 裸数据：
    x.bin       输入 x，shape = [N2, N1]
    y.bin       输入 y，shape = [N2, N1]
    golden_z.bin  x、y 逐元素相加的期望结果

示例：
    python3 scripts/gen_data.py --out data
    python3 scripts/gen_data.py --out data --shape 8 2048 --seed 2026
"""
import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 add_custom 的 float16 测试数据")
    parser.add_argument("--out", default="data", help="输出目录，默认 ./data")
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        default=[8, 2048],
        metavar=("N2", "N1"),
        help="二维张量形状，默认 8 2048",
    )
    parser.add_argument("--seed", type=int, default=2026, help="随机种子，默认 2026")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, cols = args.shape
    if rows <= 0 or cols <= 0:
        raise SystemExit("shape 的两个维度都必须为正整数")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    # 将取值限制在较小范围，确保 float16 加法不会溢出。
    x = rng.uniform(-4.0, 4.0, size=(rows, cols)).astype(np.float16)
    y = rng.uniform(-4.0, 4.0, size=(rows, cols)).astype(np.float16)
    golden_z = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.astype("<f2").tofile(out_dir / "x.bin")
    y.astype("<f2").tofile(out_dir / "y.bin")
    golden_z.astype("<f2").tofile(out_dir / "golden_z.bin")

    print(
        f"Generated {x.size} float16 elements in {out_dir} "
        f"(shape={rows}x{cols}, seed={args.seed})"
    )
    for name in ("x.bin", "y.bin", "golden_z.bin"):
        print(f"  {out_dir / name}")


if __name__ == "__main__":
    main()
